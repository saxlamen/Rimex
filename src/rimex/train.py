"""Train the ~17M Rimex Traditional Chinese Causal LM in BF16 on GPU."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import CharTokenizer


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def _iter_epoch_batches(
    data: np.memmap,
    seq_len: int,
    micro_batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
):
    """Yield `(x, y)` micro-batches of shape `[micro_batch_size, seq_len]` covering one epoch."""
    n_tokens = len(data)
    offset = int(rng.integers(0, seq_len))
    usable = n_tokens - 1 - offset
    n_seqs = usable // seq_len
    starts = offset + np.arange(n_seqs, dtype=np.int64) * seq_len
    rng.shuffle(starts)

    # Drop trailing partial micro-batch to keep shapes static (friendly to torch.compile).
    n_micro = len(starts) // micro_batch_size
    starts = starts[: n_micro * micro_batch_size]
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]

    for m in range(n_micro):
        batch_starts = starts[m * micro_batch_size : (m + 1) * micro_batch_size, None]
        idx = batch_starts + offsets  # [B, seq_len + 1]
        arr = torch.from_numpy(data[idx].astype(np.int64))
        x = arr[:, :-1].to(device, non_blocking=True)
        y = arr[:, 1:].to(device, non_blocking=True)
        yield x, y


@torch.inference_mode()
def evaluate_val(
    model: torch.nn.Module,
    val_data: np.memmap,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float]:
    """Compute mean cross-entropy loss and perplexity over the entire val.bin."""
    model.eval()
    n_seqs = (len(val_data) - 1) // seq_len
    starts = np.arange(n_seqs, dtype=np.int64) * seq_len
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]

    total_loss = 0.0
    total_tokens = 0
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    for i in range(0, len(starts), batch_size):
        batch_starts = starts[i : i + batch_size, None]
        arr = torch.from_numpy(val_data[batch_starts + offsets].astype(np.int64))
        x = arr[:, :-1].to(device, non_blocking=True)
        y = arr[:, 1:].to(device, non_blocking=True)
        with ctx:
            logits, _ = model(x, use_cache=False)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += y.numel()

    mean_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(20.0, mean_loss))
    model.train()
    return mean_loss, ppl


def train(
    data_dir: Path = Path("data"),
    ckpt_dir: Path = Path("checkpoints"),
    name: str = "rimex_17m",
    d_model: int = 384,
    n_layers: int = 8,
    n_heads: int = 6,
    ffn_dim: int = 1024,
    epochs: int = 3,
    batch_size: int = 64,
    grad_accum: int = 2,
    seq_len: int = 256,
    max_lr: float = 8e-4,
    min_lr: float | None = None,
    warmup_steps: int = 200,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_interval: int = 250,
    log_interval: int = 50,
    dropout: float = 0.05,
    use_compile: bool = True,
    seed: int = 42,
) -> dict:
    if min_lr is None:
        min_lr = max_lr * 0.1
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tokenizer = CharTokenizer.load(data_dir / "vocab.json")
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    cfg = RimexConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_dim=ffn_dim,
        max_seq_len=seq_len,
        dropout=dropout,
    )
    base_model = RimexLM(cfg).to(device)
    n_params = base_model.num_parameters(unique_only=True)
    print(f"RimexLM params: {n_params:,} | device={device} | bf16={use_bf16} | vocab={cfg.vocab_size}")

    # Weight decay only on 2D+ tensors (excluding tied duplicates automatically via unique ptrs).
    seen_ptrs: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for p in base_model.parameters():
        if not p.requires_grad or p.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(p.data_ptr())
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=max_lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    model: torch.nn.Module = base_model
    if use_compile and device.type == "cuda":
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")
        try:
            model = torch.compile(base_model)
            print("Enabled torch.compile")
        except Exception as e:
            print(f"torch.compile unavailable, falling back to eager: {e}")
            model = base_model

    seqs_per_epoch = (len(train_data) - 1) // seq_len
    micro_batches_per_epoch = seqs_per_epoch // batch_size
    steps_per_epoch = micro_batches_per_epoch // grad_accum
    total_steps = steps_per_epoch * epochs
    tokens_per_step = batch_size * grad_accum * seq_len
    print(
        f"Training plan: {epochs} epochs | {steps_per_epoch} steps/epoch | "
        f"{total_steps} total steps | {tokens_per_step:,} tok/step | "
        f"~{total_steps * tokens_per_step / 1e6:.2f}M tokens"
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"{name}_best.pt"
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    best_step = 0

    rng = np.random.default_rng(seed)
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    global_step = 0
    accum_loss = 0.0
    micro_count = 0
    t_start = time.perf_counter()
    t_log = t_start
    tokens_since_log = 0

    def save_best(step: int, val_loss: float, val_ppl: float, epoch_num: int) -> None:
        torch.save(
            {
                "config": cfg.to_dict(),
                "model_state_dict": base_model.state_dict(),
                "step": step,
                "epoch": epoch_num,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
            },
            best_ckpt_path,
        )

    model.train()
    for epoch in range(1, epochs + 1):
        for x, y in _iter_epoch_batches(train_data, seq_len, batch_size, rng, device):
            try:
                with ctx:
                    logits, _ = model(x, use_cache=False)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                    scaled_loss = loss / grad_accum
                scaled_loss.backward()
            except Exception as e:
                if model is not base_model:
                    print(f"torch.compile failed at runtime ({type(e).__name__}: {e}); falling back to eager.")
                    optimizer.zero_grad(set_to_none=True)
                    model = base_model
                    with ctx:
                        logits, _ = model(x, use_cache=False)
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                        scaled_loss = loss / grad_accum
                    scaled_loss.backward()
                else:
                    raise
            accum_loss += float(loss.item()) / grad_accum
            micro_count += 1
            tokens_since_log += x.numel()

            if micro_count < grad_accum:
                continue

            lr = get_lr(global_step, total_steps, warmup_steps, max_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            torch.nn.utils.clip_grad_norm_(base_model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            step_loss = accum_loss
            accum_loss = 0.0
            micro_count = 0

            if global_step % log_interval == 0 or global_step == 1:
                now = time.perf_counter()
                dt = max(1e-6, now - t_log)
                tok_s = tokens_since_log / dt
                vram_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024**2)
                    if device.type == "cuda"
                    else 0.0
                )
                print(
                    f"epoch {epoch}/{epochs} | step {global_step:4d}/{total_steps} | "
                    f"loss {step_loss:.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s | "
                    f"peak_vram {vram_mb:.0f} MiB | elapsed {now - t_start:.1f}s"
                )
                t_log = now
                tokens_since_log = 0

            if global_step % eval_interval == 0:
                val_loss, val_ppl = evaluate_val(
                    base_model, val_data, seq_len, batch_size, device, use_bf16
                )
                marker = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_ppl = val_ppl
                    best_step = global_step
                    save_best(global_step, val_loss, val_ppl, epoch)
                    marker = " [BEST]"
                print(
                    f"  [EVAL] step {global_step:4d} | val_loss {val_loss:.4f} | "
                    f"val_ppl {val_ppl:.2f}{marker}"
                )
                t_log = time.perf_counter()
                tokens_since_log = 0

    # Final evaluation at end of training.
    val_loss, val_ppl = evaluate_val(base_model, val_data, seq_len, batch_size, device, use_bf16)
    marker = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_ppl = val_ppl
        best_step = global_step
        save_best(global_step, val_loss, val_ppl, epochs)
        marker = " [BEST]"
    total_elapsed = time.perf_counter() - t_start
    peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    print(
        f"  [FINAL EVAL] step {global_step} | val_loss {val_loss:.4f} | "
        f"val_ppl {val_ppl:.2f}{marker}"
    )

    summary = {
        "n_params": n_params,
        "epochs": epochs,
        "total_steps": global_step,
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_ppl": round(best_val_ppl, 3),
        "final_val_loss": round(val_loss, 4),
        "final_val_ppl": round(val_ppl, 3),
        "wall_clock_sec": round(total_elapsed, 2),
        "avg_tok_per_sec": round((global_step * tokens_per_step) / max(1e-6, total_elapsed), 1),
        "peak_vram_mib": round(peak_vram, 1),
        "best_ckpt": str(best_ckpt_path),
    }
    summary_name = "train_v2_summary.json" if "v2" in name else f"{name}_summary.json"
    if name == "rimex_17m":
        summary_name = "train_summary.json"
    (ckpt_dir / summary_name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Rimex Causal LM on zh-TW corpus.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--ckpt-dir", "--out-dir", dest="ckpt_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--name", type=str, default="rimex_17m")
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--ffn-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-lr", "--lr", dest="max_lr", type=float, default=8e-4)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        name=args.name,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        use_compile=not args.no_compile,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
