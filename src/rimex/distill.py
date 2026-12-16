"""Online knowledge distillation from 26.6M Rimex teacher to 8.34M GQA student."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from rimex.model import RimexConfig, RimexLM
from rimex.tokenizer import CharTokenizer
from rimex.train import _iter_epoch_batches, evaluate_val, get_lr


def distill(
    data_dir: Path = Path("data_v2"),
    teacher_ckpt: Path = Path("checkpoints/rimex_26m_v2_best.pt"),
    out_dir: Path = Path("checkpoints"),
    name: str = "rimex_8m_gqa",
    d_model: int = 256,
    n_layers: int = 8,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    ffn_dim: int = 768,
    epochs: int = 2,
    batch_size: int = 32,
    grad_accum: int = 4,
    seq_len: int = 256,
    max_lr: float = 1e-3,
    min_lr: float = 1e-4,
    warmup_steps: int = 300,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    temperature: float = 2.0,
    alpha: float = 0.5,
    eval_interval: int = 500,
    log_interval: int = 50,
    use_compile: bool = True,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tokenizer = CharTokenizer.load(data_dir / "vocab.json")
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    # Load frozen BF16 teacher
    t_ckpt = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
    t_cfg = RimexConfig.from_dict(t_ckpt["config"])
    if t_cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Teacher vocab ({t_cfg.vocab_size}) != data vocab ({tokenizer.vocab_size})"
        )
    base_teacher = RimexLM(t_cfg)
    base_teacher.load_state_dict(t_ckpt["model_state_dict"])
    base_teacher.lm_head.weight = base_teacher.tok_emb.weight
    base_teacher.to(device=device, dtype=(torch.bfloat16 if use_bf16 else torch.float32))
    base_teacher.eval()
    for p in base_teacher.parameters():
        p.requires_grad_(False)

    # Build 8.34M GQA student
    s_cfg = RimexConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        ffn_dim=ffn_dim,
        max_seq_len=seq_len,
        dropout=0.0,
    )
    base_student = RimexLM(s_cfg).to(device)
    t_params = base_teacher.num_parameters(unique_only=True)
    s_params = base_student.num_parameters(unique_only=True)
    print(
        f"Teacher params: {t_params:,} | Student params: {s_params:,} "
        f"(d={d_model}, L={n_layers}, H={n_heads}, KV={n_kv_heads}, FFN={ffn_dim}) | "
        f"device={device} | bf16={use_bf16}"
    )

    seen_ptrs: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for p in base_student.parameters():
        if not p.requires_grad or p.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(p.data_ptr())
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=max_lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    student: torch.nn.Module = base_student
    teacher: torch.nn.Module = base_teacher
    if use_compile and device.type == "cuda":
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")
        try:
            student = torch.compile(base_student)
            teacher = torch.compile(base_teacher)
            print("Enabled torch.compile for student and teacher")
        except Exception as e:
            print(f"torch.compile unavailable, falling back to eager: {e}")
            student = base_student
            teacher = base_teacher

    seqs_per_epoch = (len(train_data) - 1) // seq_len
    micro_batches_per_epoch = seqs_per_epoch // batch_size
    steps_per_epoch = micro_batches_per_epoch // grad_accum
    total_steps = steps_per_epoch * epochs
    tokens_per_step = batch_size * grad_accum * seq_len
    print(
        f"Distillation plan: {epochs} epochs | {steps_per_epoch} steps/epoch | "
        f"{total_steps} steps | {tokens_per_step:,} tok/step | T={temperature}, alpha={alpha}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / f"{name}_best.pt"
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    best_step = 0

    rng = np.random.default_rng(seed)
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    global_step = 0
    accum_loss = 0.0
    accum_ce = 0.0
    accum_kl = 0.0
    micro_count = 0
    t_start = time.perf_counter()
    t_log = t_start
    tokens_since_log = 0

    def save_best(step: int, val_loss: float, val_ppl: float, epoch_num: int) -> None:
        torch.save(
            {
                "config": s_cfg.to_dict(),
                "model_state_dict": base_student.state_dict(),
                "step": step,
                "epoch": epoch_num,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "teacher_ckpt": str(teacher_ckpt),
            },
            best_ckpt_path,
        )

    def compute_distill_loss(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        with torch.no_grad():
            with ctx:
                t_logits, _ = teacher(x, use_cache=False)
        with ctx:
            s_logits, _ = student(x, use_cache=False)

        v_size = s_logits.shape[-1]
        s_flat = s_logits.reshape(-1, v_size).float()
        t_flat = t_logits.reshape(-1, v_size).float()

        ce_loss = F.cross_entropy(s_flat, y.reshape(-1))
        t_log_probs = F.log_softmax(t_flat / temperature, dim=-1)
        s_log_probs = F.log_softmax(s_flat / temperature, dim=-1)
        kl_loss = F.kl_div(s_log_probs, t_log_probs, log_target=True, reduction="batchmean")
        total_loss = (1.0 - alpha) * ce_loss + alpha * (temperature * temperature) * kl_loss
        return total_loss, float(ce_loss.item()), float(kl_loss.item())

    student.train()
    for epoch in range(1, epochs + 1):
        for x, y in _iter_epoch_batches(train_data, seq_len, batch_size, rng, device):
            try:
                loss, ce_val, kl_val = compute_distill_loss(x, y)
                (loss / grad_accum).backward()
            except Exception as e:
                if student is not base_student or teacher is not base_teacher:
                    print(f"torch.compile failed at runtime ({type(e).__name__}: {e}); falling back to eager.")
                    optimizer.zero_grad(set_to_none=True)
                    student = base_student
                    teacher = base_teacher
                    loss, ce_val, kl_val = compute_distill_loss(x, y)
                    (loss / grad_accum).backward()
                else:
                    raise

            accum_loss += float(loss.item()) / grad_accum
            accum_ce += ce_val / grad_accum
            accum_kl += kl_val / grad_accum
            micro_count += 1
            tokens_since_log += x.numel()

            if micro_count < grad_accum:
                continue

            lr = get_lr(global_step, total_steps, warmup_steps, max_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            torch.nn.utils.clip_grad_norm_(base_student.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            step_loss = accum_loss
            step_ce = accum_ce
            step_kl = accum_kl
            accum_loss = accum_ce = accum_kl = 0.0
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
                    f"loss {step_loss:.4f} (ce {step_ce:.4f}, kl {step_kl:.4f}) | "
                    f"lr {lr:.2e} | {tok_s:,.0f} tok/s | peak_vram {vram_mb:.0f} MiB | "
                    f"elapsed {now - t_start:.1f}s"
                )
                t_log = now
                tokens_since_log = 0

            if global_step % eval_interval == 0:
                val_loss, val_ppl = evaluate_val(
                    base_student, val_data, seq_len, batch_size, device, use_bf16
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

    val_loss, val_ppl = evaluate_val(base_student, val_data, seq_len, batch_size, device, use_bf16)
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
        "teacher_params": t_params,
        "student_params": s_params,
        "config": s_cfg.to_dict(),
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
    (out_dir / "distill_8m_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill 26.6M Rimex teacher into 8.34M GQA student.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_v2"))
    parser.add_argument("--teacher-ckpt", type=Path, default=Path("checkpoints/rimex_26m_v2_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--name", type=str, default="rimex_8m_gqa")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    distill(
        data_dir=args.data_dir,
        teacher_ckpt=args.teacher_ckpt,
        out_dir=args.out_dir,
        name=args.name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        temperature=args.temperature,
        alpha=args.alpha,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        use_compile=not args.no_compile,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
