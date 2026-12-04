"""Full end-to-end CUDA training and evaluation of SVYAZ-1M (1,048,576 neurons) on RTX 4060 Ti."""
import json
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from svyaz_1m import SVYAZ1MHybridModel

NUM_KEYS = 8
NUM_VALS = 16
FEAT_DIM = 32  # [0..7]=key one-hot, [8..23]=val one-hot, [24]=write_flag, [25]=query_flag


def make_batch(batch_size: int, seq_len: int, device: torch.device, gen: torch.Generator):
    """Multi-key state tracking with overwrites and per-step target supervision."""
    x = torch.zeros(batch_size, seq_len, FEAT_DIM, device="cpu")
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long, device="cpu")
    for b in range(batch_size):
        state = torch.randint(0, NUM_VALS, (NUM_KEYS,), generator=gen)
        for k in range(NUM_KEYS):
            x[b, k, k] = 1.0
            x[b, k, 8 + state[k]] = 1.0
            x[b, k, 24] = 1.0
        for t in range(NUM_KEYS, seq_len - 1):
            r = torch.rand(1, generator=gen).item()
            if r < 0.35:
                k = int(torch.randint(0, NUM_KEYS, (1,), generator=gen).item())
                v = int(torch.randint(0, NUM_VALS, (1,), generator=gen).item())
                state[k] = v
                x[b, t, k] = 1.0
                x[b, t, 8 + v] = 1.0
                x[b, t, 24] = 1.0
            elif r < 0.55:
                qk = int(torch.randint(0, NUM_KEYS, (1,), generator=gen).item())
                x[b, t, qk] = 1.0
                x[b, t, 25] = 1.0
                y[b, t] = state[qk]
        qk = int(torch.randint(0, NUM_KEYS, (1,), generator=gen).item())
        x[b, -1, qk] = 1.0
        x[b, -1, 25] = 1.0
        y[b, -1] = state[qk]
    return x.to(device=device, dtype=torch.bfloat16), y.to(device=device)


@torch.no_grad()
def evaluate(model, seq_len: int, device: torch.device, seed: int, batches: int = 16, batch_size: int = 8):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    correct = 0
    total = 0
    for _ in range(batches):
        x, y = make_batch(batch_size, seq_len, device, g)
        logits, _ = model(x)
        correct += int((logits[:, -1].argmax(-1) == y[:, -1]).sum().item())
        total += batch_size
    return 100.0 * correct / total


def main():
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = torch.device("cuda")
    torch.manual_seed(42)

    model = SVYAZ1MHybridModel().to(device=device, dtype=torch.bfloat16)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    neurons = model.svyaz.total_neurons
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"SVYAZ-1M Neurons: {neurons:,} | Total Params: {total_params:,} | Trainable: {trainable_params:,}")

    pre_acc = {T: evaluate(model, T, device, 9000 + T) for T in (32, 128)}
    print("Pre-training accuracy (%):", pre_acc)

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
        if step % 30 == 0:
            print(f"Step {step:3d}/{steps} | T={T} | loss={sum(losses[-30:])/30:.4f}", flush=True)

    train_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    post_acc = {T: evaluate(model, T, device, 9000 + T) for T in (32, 128, 256)}
    print("Post-training accuracy (%):", post_acc)
    print(f"Training time: {train_s:.2f}s | Peak VRAM: {peak_vram_mb:.1f} MB")

    out_dir = Path(__file__).parent
    torch.save(model.state_dict(), out_dir / "svyaz_1m_trained.pt")
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "neurons": neurons,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "steps": steps,
        "train_seconds": round(train_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "pre_train_acc": pre_acc,
        "post_train_acc": post_acc,
        "final_loss": round(losses[-1], 4),
    }
    (out_dir / "results_1m.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
