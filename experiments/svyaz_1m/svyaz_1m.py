"""SVYAZ-1M: Scalable Sparse Banked Recurrent Neural Core (1,048,576 neurons, >45M connections)."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class SVYAZ1MCore(nn.Module):
    """1,048,576-neuron (2048 banks x 512 neurons) dual-timescale recurrent core.

    Preserves BPCN principles:
    - Banked organization (2048 banks x 512 = 1,048,576 neurons)
    - Dual-timescale memory (fast + long states per neuron)
    - Sparse/factored intra-bank connections (rank-16 = 33.55M recurrent connections)
    - Cross-bank routing from host representation (d_model -> 2048 banks)
    """

    def __init__(
        self,
        d_model: int = 128,
        banks: int = 128,
        bank_size: int = 8192,
        rank: int = 16,
        read_dim: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.banks = banks
        self.bank_size = bank_size
        self.total_neurons = banks * bank_size  # 1,048,576
        self.rank = rank
        self.read_dim = read_dim

        # Cross-bank router & input encoder
        self.bank_router = nn.Linear(d_model, banks)
        self.in_proj = nn.Linear(d_model, rank)

        # Intra-bank factored recurrent connections: 2 * banks * bank_size * rank = 33,554,432
        self.w_down = nn.Parameter(torch.empty(banks, bank_size, rank))
        self.w_up = nn.Parameter(torch.empty(banks, rank, bank_size))

        # Per-neuron dual-timescale decay & gate parameters: 3 * 1,048,576 = 3,145,728
        self.decay_fast = nn.Parameter(torch.full((banks, bank_size), -1.0))
        self.decay_long = nn.Parameter(torch.full((banks, bank_size), 2.0))
        self.gate_bias = nn.Parameter(torch.zeros(banks, bank_size))

        # Bank readout: banks * bank_size * read_dim = 8,388,608 + projection
        self.w_read = nn.Parameter(torch.empty(banks, bank_size, read_dim))
        self.out_proj = nn.Linear(read_dim, d_model)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.w_down, std=1.0 / math.sqrt(self.bank_size))
        nn.init.normal_(self.w_up, std=1.0 / math.sqrt(self.rank))
        nn.init.normal_(self.w_read, std=1.0 / math.sqrt(self.bank_size))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        fast = torch.zeros(batch_size, self.banks, self.bank_size, device=device, dtype=dtype)
        long = torch.zeros(batch_size, self.banks, self.bank_size, device=device, dtype=dtype)
        return fast, long

    def step(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        """Single-step recurrent update over all 1,048,576 neurons."""
        fast, long = state  # (B, K, N)
        # Top-K sparse bank routing (k=8 out of 2048 banks) to avoid 1/2048 gradient dilution
        logits_r = self.bank_router(x_t)  # (B, K)
        topk_vals, topk_idx = torch.topk(logits_r, k=8, dim=-1)
        topk_w = F.softmax(topk_vals, dim=-1)  # (B, 8)
        route = torch.zeros_like(logits_r).scatter_(-1, topk_idx, topk_w)  # (B, K)
        u = torch.tanh(self.in_proj(x_t))  # (B, R)

        # Intra-bank recurrent drive: (B, K, N) x (K, N, R) -> (B, K, R)
        r_prev = torch.einsum("bkn,knr->bkr", fast + 0.5 * long, self.w_down)
        # Modulate input drive by bank routing weight
        drive_r = r_prev + route.unsqueeze(-1) * u.unsqueeze(1)  # (B, K, R)
        # Project back to 1,048,576 neurons: (B, K, R) x (K, R, N) -> (B, K, N)
        cand = torch.tanh(torch.einsum("bkr,krn->bkn", drive_r, self.w_up) + self.gate_bias)

        a_f = torch.sigmoid(self.decay_fast)  # (K, N)
        a_l = torch.sigmoid(self.decay_long)  # (K, N)
        # Scale sparse top-k write gate so selected banks receive full-strength updates
        write_g = (route * 8.0).clamp(max=1.0).unsqueeze(-1)  # (B, K, 1)

        fast_new = a_f * fast + (1.0 - a_f) * cand * write_g
        long_new = a_l * long + (1.0 - a_l) * fast_new * write_g

        # Readout weighted by bank route: (B, K, N) x (K, N, D_r) -> (B, K, D_r)
        bank_out = torch.einsum("bkn,knd->bkd", fast_new + long_new, self.w_read)
        pooled = (route.unsqueeze(-1) * bank_out).sum(dim=1)  # (B, D_r)
        out = self.out_proj(pooled)  # (B, d_model)
        return out, (fast_new, long_new)

    def forward(self, x: torch.Tensor, state=None):
        b, t, _ = x.shape
        if state is None:
            state = self.init_state(b, x.device, x.dtype)
        outs = []
        for i in range(t):
            o, state = self.step(x[:, i], state)
            outs.append(o)
        return torch.stack(outs, dim=1), state


class SVYAZ1MHybridModel(nn.Module):
    """2-layer Transformer with SVYAZ-1M (1,048,576 neurons) integrated in FFN1."""

    def __init__(self, vocab_in: int = 32, num_classes: int = 16, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Linear(vocab_in, d_model)
        self.svyaz = SVYAZ1MCore(d_model=d_model)
        self.mix = nn.Linear(2 * d_model, 1)
        nn.init.constant_(self.mix.bias, 0.0)

        self.attn1 = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=256, batch_first=True, norm_first=True)
        self.attn2 = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=256, batch_first=True, norm_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor, state=None):
        h0 = self.emb(x)
        t = h0.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device, dtype=x.dtype)
        h = self.attn1(h0, src_mask=mask, is_causal=True)
        rec, state = self.svyaz(h, state)
        g = torch.sigmoid(self.mix(torch.cat((h, rec), dim=-1)))
        h = h + g * rec
        h = self.attn2(h, src_mask=mask, is_causal=True)
        return self.head(h), state
