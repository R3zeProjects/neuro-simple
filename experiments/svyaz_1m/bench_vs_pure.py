"""Pure Transformer baseline on the exact same task/seed/steps as SVYAZ-1M."""
import json
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from train_svyaz_1m import NUM_VALS, FEAT_DIM, make_batch, evaluate


class PureTransformerBaseline(nn.Module):
    def __init__(self, vocab_in: int = FEAT_DIM, num_classes: int = NUM_VALS, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Linear(vocab_in, d_model)
        self.attn1 = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=256, batch_first=True, norm_first=True)
        self.attn2 = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=256, batch_first=True, norm_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor):
        h = self.emb(x)
        t = h.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device, dtype=x.dtype)
        h = self.attn1(h, src_mask=mask, is_causal=True)
        h = self.attn2(h, src_mask=mask, is_causal=True)
        return self.head(h), None


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = PureTransformerBaseline().to(device=device, dtype=torch.bfloat16)
    params = sum(p.numel() for p in model.parameters())
    print(f"Pure Transformer Params: {params:,}")

    pre_acc = {T: evaluate(model, T, device, 9000 + T) for T in (32, 128)}
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    g_train = torch.Generator().manual_seed(1234)
    steps = 240
    batch_size = 8
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    losses = []
    for step in range(1, steps + 1):
        model.train()
        T = 32 if step % 2 == 1 else 64
        x, y = make_batch(batch_size, T, device, g_train)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, NUM_VALS), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 60 == 0:
            print(f"Step {step:3d}/{steps} | loss={sum(losses[-60:])/60:.4f}", flush=True)

    train_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    post_acc = {T: evaluate(model, T, device, 9000 + T) for T in (32, 128, 256)}

    out = {
        "model": "PureTransformerBaseline",
        "params": params,
        "train_seconds": round(train_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "pre_train_acc": pre_acc,
        "post_train_acc": post_acc,
        "final_loss": round(losses[-1], 4),
    }
    (Path(__file__).parent / "results_pure.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
