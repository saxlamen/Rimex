"""CLI for Rimex benchmark evaluation (GPU/CPU/INT8) and interactive terminal typing."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import re
import time
from typing import Optional
import warnings

import torch
import torch.nn as nn

from rimex.decoder import BeamSearchDecoder, Candidate, RollingContextSession
from rimex.memory import FastMemory
from rimex.model import RimexConfig, RimexLM
from rimex.shuangpin import segment_xiaohe
from rimex.tokenizer import CharTokenizer

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CKPT = _PROJECT_ROOT / "checkpoints" / "rimex_26m_v2_best.pt"
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data_v2"
_DEFAULT_MEMORY_PATH = _PROJECT_ROOT / "data" / "user_memory.json"
_DEFAULT_EVAL_JSON = _PROJECT_ROOT / "checkpoints" / "eval_v2_results.json"

DEFAULT_BEAM_SIZE = 12
DEFAULT_PRIOR_WEIGHT = 0.6
DEFAULT_LEXICON_WEIGHT = 0.4


def load_optional_v2_assets(
    data_dir: Path,
) -> tuple[Optional[dict[str, dict[str, float]]], Optional[dict[str, float]]]:
    """Load optional xiaohe_priors.json and essay_phrases.json from ``data_dir`` if present."""
    priors_path = data_dir / "xiaohe_priors.json"
    essay_path = data_dir / "essay_phrases.json"
    priors = json.loads(priors_path.read_text(encoding="utf-8")) if priors_path.exists() else None
    essay = json.loads(essay_path.read_text(encoding="utf-8")) if essay_path.exists() else None
    return priors, essay


def load_model_and_assets(
    ckpt_path: Path,
    data_dir: Path,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[RimexLM, CharTokenizer, dict[str, list[int]]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = RimexConfig.from_dict(ckpt["config"])
    model = RimexLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    # Re-tie weights explicitly after load_state_dict.
    model.lm_head.weight = model.tok_emb.weight
    model.to(device=device, dtype=dtype)
    model.eval()

    tokenizer = CharTokenizer.load(data_dir / "vocab.json")
    xiaohe_index: dict[str, list[int]] = json.loads(
        (data_dir / "xiaohe_index.json").read_text(encoding="utf-8")
    )
    return model, tokenizer, xiaohe_index


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_benchmark(
    decoder: BeamSearchDecoder,
    entries: list[dict],
    beam_size: int = 8,
    top_k: int = 5,
    typo_tolerance: bool = False,
    warmup_n: int = 5,
) -> tuple[dict, list[dict]]:
    """Evaluate a decoder over benchmark_200.jsonl and measure real latency."""
    device = decoder.device
    for entry in entries[:warmup_n]:
        decoder.decode(
            entry["xiaohe"],
            context_text=entry["context"],
            beam_size=beam_size,
            top_k=top_k,
            typo_tolerance=typo_tolerance,
        )
    _sync_if_cuda(device)

    total_chars = 0
    correct_chars = 0
    top1_hits = 0
    top5_hits = 0
    total_syllables = 0
    total_time_s = 0.0

    ctx_stats = {
        "no_context": {"n": 0, "chars": 0, "correct_chars": 0, "top1": 0, "top5": 0},
        "with_context": {"n": 0, "chars": 0, "correct_chars": 0, "top1": 0, "top5": 0},
    }
    source_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "chars": 0, "correct_chars": 0, "top1": 0, "top5": 0}
    )
    predictions: list[dict] = []

    for entry in entries:
        target = entry["target"]
        keys = entry["xiaohe"]
        ctx = entry["context"]
        src = entry.get("source", "unknown")
        n_syl = len(entry["syllables"])

        _sync_if_cuda(device)
        t0 = time.perf_counter()
        cands: list[Candidate] = decoder.decode(
            keys,
            context_text=ctx,
            beam_size=beam_size,
            top_k=top_k,
            typo_tolerance=typo_tolerance,
        )
        _sync_if_cuda(device)
        dt = time.perf_counter() - t0
        total_time_s += dt
        total_syllables += n_syl

        top1 = cands[0].text if cands else ""
        top5_texts = [c.text for c in cands[:5]]
        char_matches = sum(1 for a, b in zip(top1, target) if a == b)
        is_top1 = int(top1 == target)
        is_top5 = int(target in top5_texts)

        total_chars += len(target)
        correct_chars += char_matches
        top1_hits += is_top1
        top5_hits += is_top5

        bucket = ctx_stats["with_context" if ctx else "no_context"]
        bucket["n"] += 1
        bucket["chars"] += len(target)
        bucket["correct_chars"] += char_matches
        bucket["top1"] += is_top1
        bucket["top5"] += is_top5

        sb = source_stats[src]
        sb["n"] += 1
        sb["chars"] += len(target)
        sb["correct_chars"] += char_matches
        sb["top1"] += is_top1
        sb["top5"] += is_top5

        predictions.append(
            {
                "id": entry["id"],
                "source": src,
                "context": ctx,
                "target": target,
                "top1": top1,
                "top5": top5_texts,
                "top1_hit": bool(is_top1),
                "top5_hit": bool(is_top5),
                "char_acc": round(char_matches / max(1, len(target)), 4),
            }
        )

    def summarize(b: dict[str, int]) -> dict[str, float | int]:
        n = max(1, b["n"])
        c = max(1, b["chars"])
        return {
            "count": b["n"],
            "char_acc": round(b["correct_chars"] / c, 4),
            "top1_acc": round(b["top1"] / n, 4),
            "top5_acc": round(b["top5"] / n, 4),
        }

    n_total = max(1, len(entries))
    metrics = {
        "total_sentences": len(entries),
        "total_syllables": total_syllables,
        "char_acc": round(correct_chars / max(1, total_chars), 4),
        "top1_acc": round(top1_hits / n_total, 4),
        "top5_acc": round(top5_hits / n_total, 4),
        "ms_per_syllable": round((total_time_s * 1000.0) / max(1, total_syllables), 3),
        "ms_per_sentence": round((total_time_s * 1000.0) / n_total, 3),
        "by_context": {k: summarize(v) for k, v in ctx_stats.items()},
        "by_source": {k: summarize(v) for k, v in sorted(source_stats.items())},
    }
    return metrics, predictions


def _quantize_dynamic_int8(cpu_model: RimexLM) -> RimexLM:
    """Apply PyTorch dynamic INT8 quantization to Linear layers (unties lm_head safely)."""
    q_src = copy.deepcopy(cpu_model)
    # Untie lm_head before quantizing Linear layers so Embedding and Linear quantize cleanly.
    q_src.lm_head.weight = nn.Parameter(q_src.tok_emb.weight.detach().clone())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=UserWarning, message=r".*quantize.*")
        q_model = torch.ao.quantization.quantize_dynamic(q_src, {nn.Linear}, dtype=torch.qint8)
    q_model.eval()
    return q_model


_PUNCT_TO_FULLWIDTH: dict[str, str] = {
    ",": "，",
    ".": "。",
    "?": "？",
    "!": "！",
    ";": "；",
    ":": "：",
}
_SELECT_CONT_RE = re.compile(r"^([1-5])([,，.。!！?？;；:：、]*)(?:\s+(.*))?$")
_SELECT_ATTACHED_RE = re.compile(r"^([1-5])([,，.。!！?？;；:：、]+)([a-zA-Z].*)$")
_CLAUSE_TOKEN_RE = re.compile(r"([a-zA-Z]+)([^a-zA-Z]*)")


def _normalize_sep(sep: str) -> str:
    """Normalize clause separator: drop pure ASCII spaces, convert ASCII punct to full-width."""
    out: list[str] = []
    for ch in sep:
        if ch.isspace():
            continue
        out.append(_PUNCT_TO_FULLWIDTH.get(ch, ch))
    return "".join(out)


def parse_select_and_continue(raw: str) -> Optional[tuple[int, str, str]]:
    """Parse ``'1'``, ``'1,'``, ``'1 hvbuqi'``, or ``'1, hvbuqi'`` into ``(idx, punct, rest)``."""
    s = raw.strip()
    m = _SELECT_ATTACHED_RE.match(s)
    if m:
        idx = int(m.group(1)) - 1
        punct = _normalize_sep(m.group(2))
        rest = m.group(3).strip()
        return idx, punct, rest

    m = _SELECT_CONT_RE.match(s)
    if m:
        idx = int(m.group(1)) - 1
        punct = _normalize_sep(m.group(2))
        rest = (m.group(3) or "").strip()
        return idx, punct, rest

    return None


def parse_multi_clause_input(raw: str) -> list[tuple[str, str]]:
    """Parse single or multi-clause Xiaohe input with spaces/punctuation into ``[(keys, sep), ...]``."""
    s = raw.strip()
    if not s:
        return []
    clauses: list[tuple[str, str]] = []
    pos = 0
    for m in _CLAUSE_TOKEN_RE.finditer(s):
        if m.start() != pos:
            leading = s[pos : m.start()].strip()
            if leading:
                raise ValueError(f"Unexpected characters before keystream: {leading!r}")
        keys = m.group(1).lower()
        sep = _normalize_sep(m.group(2))
        clauses.append((keys, sep))
        pos = m.end()
    if pos != len(s):
        trailing = s[pos:].strip()
        if trailing:
            raise ValueError(f"Unexpected trailing characters: {trailing!r}")
    return clauses


def decode_clauses_with_session(
    session: RollingContextSession,
    clauses: list[tuple[str, str]],
    beam_size: int = 8,
    top_k: int = 5,
    typo_tolerance: bool = False,
) -> tuple[list[Candidate], int, Optional[str]]:
    """Decode 1 or more ``(keys, sep)`` clauses against a session without mutating it."""
    if not clauses:
        return [], 0, None

    total_syls = 0
    for keys, _ in clauses:
        total_syls += len(segment_xiaohe(keys, strict=False))

    if len(clauses) == 1 and clauses[0][1] == "":
        keys = clauses[0][0]
        cands = session.decode(
            keys, beam_size=beam_size, top_k=top_k, typo_tolerance=typo_tolerance
        )
        return cands, total_syls, keys

    preview_ctx = session.context_text
    prefix_text = ""
    for keys, sep in clauses[:-1]:
        step_cands = session.decoder.decode(
            keys,
            context_text=preview_ctx,
            beam_size=beam_size,
            top_k=1,
            typo_tolerance=typo_tolerance,
        )
        if not step_cands:
            return [], total_syls, None
        piece = step_cands[0].text + sep
        prefix_text += piece
        preview_ctx += piece

    last_keys, last_sep = clauses[-1]
    final_cands = session.decoder.decode(
        last_keys,
        context_text=preview_ctx,
        beam_size=beam_size,
        top_k=top_k,
        typo_tolerance=typo_tolerance,
    )
    combined = [
        Candidate(
            text=prefix_text + c.text + last_sep,
            score=c.score,
            token_ids=c.token_ids,
        )
        for c in final_cands
    ]
    return combined, total_syls, None


def cmd_eval(args: argparse.Namespace) -> None:
    if args.benchmark is not None:
        bench_path = args.benchmark
    elif (args.data_dir / "benchmark_tw_200.jsonl").exists():
        bench_path = args.data_dir / "benchmark_tw_200.jsonl"
    else:
        bench_path = args.data_dir / "benchmark_200.jsonl"

    bench_entries = [
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    xiaohe_priors, essay_phrases = load_optional_v2_assets(args.data_dir)
    results: dict = {
        "benchmark": str(bench_path),
        "ckpt": str(args.ckpt),
        "prior_weight": args.prior_weight,
        "lexicon_weight": args.lexicon_weight,
        "beam_size": args.beam_size,
    }

    # 1. GPU BF16 evaluation
    if torch.cuda.is_available():
        gpu_dev = torch.device("cuda")
        gpu_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        gpu_model, tok, xindex = load_model_and_assets(args.ckpt, args.data_dir, gpu_dev, dtype=gpu_dtype)
        gpu_decoder = BeamSearchDecoder(
            gpu_model,
            tok,
            xindex,
            xiaohe_priors=xiaohe_priors,
            prior_weight=args.prior_weight,
            essay_phrases=essay_phrases,
            lexicon_weight=args.lexicon_weight,
            device=gpu_dev,
        )
        gpu_metrics, predictions = evaluate_benchmark(
            gpu_decoder,
            bench_entries,
            beam_size=args.beam_size,
            top_k=5,
            typo_tolerance=args.typo_tolerance,
        )
        results["gpu_bf16"] = gpu_metrics

        # Explicit check on mwyzoohvbuqi: raw vs {"喔": 2.0}
        raw_cands = gpu_decoder.decode("mwyzoohvbuqi", beam_size=args.beam_size, top_k=5)
        gpu_decoder.set_preference("喔", 2.0)
        pref_cands = gpu_decoder.decode("mwyzoohvbuqi", beam_size=args.beam_size, top_k=5)
        results["mwyzoohvbuqi_check"] = {
            "raw": [{"text": c.text, "score": round(c.score, 3)} for c in raw_cands],
            "with_pref_wo_2.0": [{"text": c.text, "score": round(c.score, 3)} for c in pref_cands],
        }
    else:
        predictions = []

    # 2. CPU FP32 evaluation
    cpu_dev = torch.device("cpu")
    cpu_model, tok, xindex = load_model_and_assets(args.ckpt, args.data_dir, cpu_dev, dtype=torch.float32)
    if not args.skip_cpu_fp32:
        cpu_decoder = BeamSearchDecoder(
            cpu_model,
            tok,
            xindex,
            xiaohe_priors=xiaohe_priors,
            prior_weight=args.prior_weight,
            essay_phrases=essay_phrases,
            lexicon_weight=args.lexicon_weight,
            device=cpu_dev,
        )
        cpu_metrics, cpu_preds = evaluate_benchmark(
            cpu_decoder,
            bench_entries,
            beam_size=args.beam_size,
            top_k=5,
            typo_tolerance=args.typo_tolerance,
        )
        results["cpu_fp32"] = cpu_metrics
        if not predictions:
            predictions = cpu_preds

    # 3. CPU Dynamic INT8 evaluation
    int8_model = _quantize_dynamic_int8(cpu_model)
    int8_decoder = BeamSearchDecoder(
        int8_model,
        tok,
        xindex,
        xiaohe_priors=xiaohe_priors,
        prior_weight=args.prior_weight,
        essay_phrases=essay_phrases,
        lexicon_weight=args.lexicon_weight,
        device=cpu_dev,
    )
    int8_metrics, int8_preds = evaluate_benchmark(
        int8_decoder,
        bench_entries,
        beam_size=args.beam_size,
        top_k=5,
        typo_tolerance=args.typo_tolerance,
    )
    results["cpu_int8"] = int8_metrics
    if not predictions:
        predictions = int8_preds

    print("=== BENCHMARK EVALUATION SUMMARY ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))

    # Select 10 illustrative samples (5 hits including curated_tw/context, 5 misses if any).
    hits = [p for p in predictions if p["top1_hit"]]
    misses = [p for p in predictions if not p["top1_hit"]]
    sample_hits = hits[:5]
    sample_misses = misses[:5]
    samples = sample_hits + sample_misses
    if len(samples) < 10:
        samples.extend(hits[5 : 5 + (10 - len(samples))])

    print("\n=== 10 SAMPLE PREDICTIONS (HITS & MISSES) ===")
    for p in samples:
        status = "HIT" if p["top1_hit"] else ("TOP5" if p["top5_hit"] else "MISS")
        print(
            f"[{status}] id={p['id']} ({p['source']}) ctx={p['context']!r} | "
            f"target={p['target']} | top1={p['top1']} | top5={p['top5']}"
        )

    if args.save_json:
        args.save_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_type(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model, tok, xindex = load_model_and_assets(args.ckpt, args.data_dir, device, dtype=dtype)
    if args.int8 and device.type == "cpu":
        model = _quantize_dynamic_int8(model)

    xiaohe_priors, essay_phrases = load_optional_v2_assets(args.data_dir)
    memory = None if args.no_memory else FastMemory(args.memory_path)
    decoder = BeamSearchDecoder(
        model,
        tok,
        xindex,
        char_preferences={
            "喔": 1.5,
            "哦": -1.5,
            "欸": 1.5,
            "誒": -2.0,
            "臺": -1.5,
            "裏": -2.0,
            "着": -2.0,
        },
        memory=memory,
        xiaohe_priors=xiaohe_priors,
        prior_weight=args.prior_weight,
        essay_phrases=essay_phrases,
        lexicon_weight=args.lexicon_weight,
        device=device,
    )
    session = RollingContextSession(decoder, window_keep=128, max_len=model.cfg.max_seq_len)
    typo_tol = False
    pending_cands: list[Candidate] = []
    last_single_keys: Optional[str] = None

    print(
        f"Rimex Interactive Xiaohe IME ({device}, int8={args.int8 and device.type == 'cpu'}, "
        f"pref={{喔:1.5, 哦:-1.5, 欸:1.5, 誒:-2.0, 臺:-1.5, 裏:-2.0, 着:-2.0}}, rolling_ctx=128-{model.cfg.max_seq_len})\n"
        "Commands: Enter=commit #1 | 1-5 [next_keys]=commit & continue | "
        ":add <keys> <phrase> | :del <phrase> | :mem | :ctx | :clear | :pref <ch> <bias> | :typo on|off | :quit"
    )

    def commit_selection(idx: int, punct: str = "") -> bool:
        nonlocal pending_cands, last_single_keys
        if idx >= len(pending_cands):
            print(f"Only {len(pending_cands)} candidates available.")
            return False
        chosen = pending_cands[idx].text
        if memory is not None and last_single_keys is not None and idx >= 1:
            memory.record(last_single_keys, chosen)
        committed = chosen + punct
        session.commit(committed)
        print(f"Committed: {committed} | ctx({session.context_len}): {session.context_text}")
        pending_cands = []
        last_single_keys = None
        return True

    while True:
        try:
            raw = input("xiaohe> ").strip()
        except EOFError:
            print()
            break
        if not raw:
            if pending_cands:
                commit_selection(0)
            continue

        if raw == ":quit":
            break
        if raw == ":ctx":
            print(f"Context ({session.context_len} tokens): {session.context_text}")
            continue
        if raw == ":clear":
            session.clear()
            pending_cands = []
            last_single_keys = None
            print("Context cleared.")
            continue
        if raw == ":mem":
            if memory is None:
                print("FastMemory is disabled.")
            else:
                rows = memory.list_all()
                if not rows:
                    print("FastMemory is empty.")
                else:
                    for r in rows:
                        print(f"  {r['keys']} -> {r['phrase']} (count={r['count']}, boost={r['boost']:.2f})")
            continue
        if raw.startswith(":add "):
            if memory is None:
                print("FastMemory is disabled.")
                continue
            parts = raw.split(None, 2)
            if len(parts) != 3:
                print("Usage: :add <xiaohe> <phrase>")
                continue
            keys_arg, phrase_arg = parts[1].strip().lower(), parts[2].strip()
            try:
                segment_xiaohe(keys_arg, strict=False)
            except ValueError as e:
                print(f"Invalid Xiaohe keys: {e}")
                continue
            memory.record(keys_arg, phrase_arg)
            print(f"Added to FastMemory: {keys_arg} -> {phrase_arg}")
            continue
        if raw.startswith(":del "):
            if memory is None:
                print("FastMemory is disabled.")
                continue
            phrase_arg = raw.split(None, 1)[1].strip()
            removed = memory.delete(phrase_arg)
            print(f"Removed {removed} entry(ies) for {phrase_arg!r}.")
            continue
        if raw.startswith(":typo "):
            val = raw.split(None, 1)[1].strip().lower()
            typo_tol = val in ("on", "true", "1")
            print(f"Typo tolerance: {typo_tol}")
            continue
        if raw.startswith(":pref "):
            parts = raw.split()
            if len(parts) == 3:
                decoder.set_preference(parts[1], float(parts[2]))
                print(f"Preference set: {parts[1]} -> {float(parts[2])}")
            else:
                print("Usage: :pref <char> <bias>")
            continue

        if pending_cands:
            sel = parse_select_and_continue(raw)
            if sel is not None:
                idx, punct, rest = sel
                if not commit_selection(idx, punct=punct):
                    continue
                if not rest:
                    continue
                raw = rest

        try:
            clauses = parse_multi_clause_input(raw)
            if not clauses:
                continue
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            pending_cands, n_syl, last_single_keys = decode_clauses_with_session(
                session,
                clauses,
                beam_size=args.beam_size,
                top_k=5,
                typo_tolerance=typo_tol,
            )
            _sync_if_cuda(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        except ValueError as e:
            print(f"Invalid keystream: {e}")
            continue

        if not pending_cands:
            print("No valid candidates found (try :typo on).")
            continue

        cand_str = " | ".join(f"{i + 1}.{c.text} ({c.score:.2f})" for i, c in enumerate(pending_cands))
        print(f"[{dt_ms:.2f} ms, {dt_ms / max(1, n_syl):.2f} ms/syl] {cand_str}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="rimex", description="Rimex Xiaohe Shuangpin IME CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate checkpoint on benchmark JSONL")
    p_eval.add_argument("--ckpt", type=Path, default=_DEFAULT_CKPT)
    p_eval.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA_DIR)
    p_eval.add_argument("--benchmark", type=Path, default=None)
    p_eval.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE)
    p_eval.add_argument("--prior-weight", type=float, default=DEFAULT_PRIOR_WEIGHT)
    p_eval.add_argument("--lexicon-weight", type=float, default=DEFAULT_LEXICON_WEIGHT)
    p_eval.add_argument("--skip-cpu-fp32", action="store_true")
    p_eval.add_argument("--typo-tolerance", action="store_true")
    p_eval.add_argument("--save-json", type=Path, default=_DEFAULT_EVAL_JSON)
    p_eval.set_defaults(func=cmd_eval)

    p_type = sub.add_parser("type", help="Interactive terminal Xiaohe IME session")
    p_type.add_argument("--ckpt", type=Path, default=_DEFAULT_CKPT)
    p_type.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA_DIR)
    p_type.add_argument("--memory-path", type=Path, default=_DEFAULT_MEMORY_PATH)
    p_type.add_argument("--beam-size", type=int, default=DEFAULT_BEAM_SIZE)
    p_type.add_argument("--prior-weight", type=float, default=DEFAULT_PRIOR_WEIGHT)
    p_type.add_argument("--lexicon-weight", type=float, default=DEFAULT_LEXICON_WEIGHT)
    p_type.add_argument("--device", type=str, default=None)
    p_type.add_argument("--int8", action="store_true")
    p_type.add_argument("--no-memory", action="store_true")
    p_type.set_defaults(func=cmd_type)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
