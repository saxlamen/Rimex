"""Compact character-level tokenizer, Xiaohe reverse index, and binary corpus packing."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np
from tqdm import tqdm

from rimex.data_prep import _CANTONESE_CHARS, _SIMPLIFIED_ONLY_CHARS
from rimex.lexicon import (
    build_calibrated_xiaohe_index_and_priors,
    build_xiaohe_char_index,
)

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
_HAN_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]$")


class CharTokenizer:
    """Character-level tokenizer for pure Traditional Chinese Causal LM."""

    def __init__(self, itos: list[str]) -> None:
        self.itos = list(itos)
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.eos_id = self.stoi[EOS_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        unk = self.unk_id
        stoi = self.stoi
        ids.extend(stoi.get(ch, unk) for ch in text)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        special = {self.pad_id, self.bos_id, self.eos_id}
        chars: list[str] = []
        for idx in ids:
            if skip_special and idx in special:
                continue
            if 0 <= idx < len(self.itos):
                chars.append(self.itos[idx])
        return "".join(chars)

    def save(self, path: Path) -> None:
        payload = {
            "itos": self.itos,
            "stoi": self.stoi,
            "special_tokens": {
                "pad": self.pad_id,
                "bos": self.bos_id,
                "eos": self.eos_id,
                "unk": self.unk_id,
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["itos"])


def build_vocab_from_file(
    train_path: Path,
    min_freq: int = 5,
    max_vocab_size: int = 8192,
) -> tuple[CharTokenizer, Counter[str]]:
    """Build a compact character vocabulary from train.txt capped at ``max_vocab_size``."""
    counts: Counter[str] = Counter()
    with train_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Counting chars in train.txt", unit="lines"):
            s = line.rstrip("\n")
            if s:
                counts.update(s)

    # Sort all eligible characters by descending frequency, tie-break by codepoint.
    eligible = [
        (ch, cnt)
        for ch, cnt in counts.items()
        if cnt >= min_freq and ch not in SPECIAL_TOKENS
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))

    capacity = max_vocab_size - len(SPECIAL_TOKENS)
    itos = list(SPECIAL_TOKENS) + [ch for ch, _ in eligible[:capacity]]
    return CharTokenizer(itos), counts


def build_xiaohe_token_index_and_priors(
    tokenizer: CharTokenizer,
    train_path: Path | None = None,
    max_calibration_lines: int = 500_000,
) -> tuple[dict[str, list[int]], dict[str, dict[str, float]]]:
    """Build calibrated ``xiaohe_index`` and ``xiaohe_priors`` keyed by token_id."""
    han_chars = [ch for ch in tokenizer.itos if _HAN_CHAR_RE.match(ch)]
    if train_path is not None and train_path.exists():
        with train_path.open("r", encoding="utf-8") as f:
            char_index, char_priors = build_calibrated_xiaohe_index_and_priors(
                han_chars,
                tqdm(f, total=max_calibration_lines, desc="Calibrating index+priors", unit="lines"),
                max_lines=max_calibration_lines,
            )
    else:
        char_index = build_xiaohe_char_index(han_chars)
        char_priors = {}

    token_index: dict[str, list[int]] = {}
    token_priors: dict[str, dict[str, float]] = {}
    for code, chars in sorted(char_index.items()):
        token_index[code] = [tokenizer.stoi[ch] for ch in chars]
        if code in char_priors:
            token_priors[code] = {
                str(tokenizer.stoi[ch]): char_priors[code][ch]
                for ch in chars
                if ch in char_priors[code]
            }
    return token_index, token_priors


def build_xiaohe_token_index(
    tokenizer: CharTokenizer,
    train_path: Path | None = None,
    max_calibration_lines: int = 250_000,
) -> dict[str, list[int]]:
    """Build 2-letter Xiaohe code -> list[token_id] index using vocab Han chars."""
    token_index, _ = build_xiaohe_token_index_and_priors(
        tokenizer, train_path=train_path, max_calibration_lines=max_calibration_lines
    )
    return token_index


def extract_essay_phrases(
    essay_path: Path,
    tokenizer: CharTokenizer,
    output_path: Path,
    min_freq: int = 200,
    min_len: int = 2,
    max_len: int = 4,
) -> dict:
    """Extract clean 2-4 char Traditional Chinese phrases from Rime essay.txt."""
    phrase_freqs: dict[str, int] = {}
    max_freq = 0
    stoi = tokenizer.stoi
    unk = tokenizer.unk_id

    with essay_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            phrase, freq_s = parts[0], parts[1]
            if not (min_len <= len(phrase) <= max_len):
                continue
            if not all(_HAN_CHAR_RE.match(ch) for ch in phrase):
                continue
            if any(ch in _SIMPLIFIED_ONLY_CHARS or ch in _CANTONESE_CHARS for ch in phrase):
                continue
            if any(stoi.get(ch, unk) == unk for ch in phrase):
                continue
            freq = int(freq_s)
            if freq < min_freq:
                continue
            phrase_freqs[phrase] = freq
            if freq > max_freq:
                max_freq = freq

    denom = math.log1p(max_freq) if max_freq > 0 else 1.0
    normalized = {
        phrase: round(math.log1p(freq) / denom, 4)
        for phrase, freq in phrase_freqs.items()
    }
    output_path.write_text(
        json.dumps(normalized, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return {
        "phrase_count": len(normalized),
        "max_freq": max_freq,
        "min_freq": min_freq,
        "file_bytes": output_path.stat().st_size,
        "output_path": str(output_path),
    }


def pack_to_bin(txt_path: Path, bin_path: Path, tokenizer: CharTokenizer) -> dict[str, int]:
    """Pack text lines with <BOS> ... <EOS> into a flat uint16 numpy binary file."""
    total_tokens = 0
    total_lines = 0
    unk_tokens = 0
    chunk: list[int] = []
    chunk_flush = 1_000_000

    with txt_path.open("r", encoding="utf-8") as fin, bin_path.open("wb") as fout:
        for line in tqdm(fin, desc=f"Packing {txt_path.name}", unit="lines"):
            s = line.rstrip("\n")
            if not s:
                continue
            ids = tokenizer.encode(s, add_bos=True, add_eos=True)
            total_lines += 1
            total_tokens += len(ids)
            unk_tokens += sum(1 for i in ids if i == tokenizer.unk_id)
            chunk.extend(ids)
            if len(chunk) >= chunk_flush:
                np.asarray(chunk, dtype=np.uint16).tofile(fout)
                chunk.clear()
        if chunk:
            np.asarray(chunk, dtype=np.uint16).tofile(fout)

    return {
        "lines": total_lines,
        "tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": round(unk_tokens / max(1, total_tokens), 6),
    }


def _check_entry_oracle(
    entry: dict,
    tokenizer: CharTokenizer,
    xiaohe_index: dict[str, list[int]],
) -> bool:
    target = entry["target"]
    syllables = entry["syllables"]
    if len(target) != len(syllables):
        return False
    for ch, syl in zip(target, syllables):
        tid = tokenizer.stoi.get(ch, tokenizer.unk_id)
        if tid == tokenizer.unk_id:
            return False
        if tid not in xiaohe_index.get(syl, ()):
            return False
    return True


def verify_and_fix_benchmark_oracle(
    bench_path: Path,
    tokenizer: CharTokenizer,
    xiaohe_index: dict[str, list[int]],
    backup_path: Path | None = None,
) -> dict[str, float | int]:
    """Verify 100% oracle reachability on benchmark_200.jsonl, replacing rare OOV items if needed."""
    entries = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    backup_entries: list[dict] = []
    if backup_path and backup_path.exists():
        backup_entries = [
            json.loads(line) for line in backup_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    valid_backup = [e for e in backup_entries if _check_entry_oracle(e, tokenizer, xiaohe_index)]
    used_targets = {e["target"] for e in entries if _check_entry_oracle(e, tokenizer, xiaohe_index)}

    fixed_entries: list[dict] = []
    replaced = 0
    for entry in entries:
        if _check_entry_oracle(entry, tokenizer, xiaohe_index):
            fixed_entries.append(entry)
        else:
            replacement = None
            while valid_backup:
                cand = valid_backup.pop(0)
                if cand["target"] not in used_targets:
                    replacement = cand
                    used_targets.add(cand["target"])
                    break
            if replacement is None:
                raise RuntimeError(f"Benchmark entry failed oracle check with no valid backup: {entry}")
            fixed_entries.append(replacement)
            replaced += 1

    # Re-index IDs cleanly and save if replaced.
    for idx, entry in enumerate(fixed_entries):
        entry["id"] = idx
    with bench_path.open("w", encoding="utf-8") as f:
        for entry in fixed_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    passed = sum(1 for e in fixed_entries if _check_entry_oracle(e, tokenizer, xiaohe_index))
    oracle_acc = passed / max(1, len(fixed_entries))
    if oracle_acc < 1.0:
        raise RuntimeError(f"Benchmark oracle check failed: {passed}/{len(fixed_entries)}")

    return {
        "benchmark_total": len(fixed_entries),
        "benchmark_passed": passed,
        "oracle_accuracy": oracle_acc,
        "replaced_oov_entries": replaced,
    }


def check_benchmark_oracle_readonly(
    bench_path: Path,
    tokenizer: CharTokenizer,
    xiaohe_index: dict[str, list[int]],
) -> dict:
    """Check oracle reachability on an external benchmark JSONL without mutating it."""
    entries = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = 0
    failures = []
    for entry in entries:
        if _check_entry_oracle(entry, tokenizer, xiaohe_index):
            passed += 1
        else:
            missing = [
                (ch, syl)
                for ch, syl in zip(entry["target"], entry["syllables"])
                if tokenizer.stoi.get(ch, tokenizer.unk_id) not in xiaohe_index.get(syl, ())
            ]
            failures.append({"id": entry["id"], "target": entry["target"], "missing": missing})
    return {
        "benchmark_total": len(entries),
        "benchmark_passed": passed,
        "oracle_accuracy": passed / max(1, len(entries)),
        "failures": failures,
    }


def run_tokenizer_pipeline(
    data_dir: Path = Path("data"),
    min_freq: int = 5,
    max_vocab_size: int = 8192,
    calibration_lines: int = 500_000,
    essay_path: Path | None = None,
    extra_bench_path: Path | None = None,
) -> dict:
    """Build vocab, xiaohe_index, xiaohe_priors, essay_phrases, and uint16 .bin splits."""
    train_txt = data_dir / "train.txt"
    val_txt = data_dir / "val.txt"
    bench_jsonl = (
        data_dir / "benchmark_tw_200.jsonl"
        if (data_dir / "benchmark_tw_200.jsonl").exists()
        else data_dir / "benchmark_200.jsonl"
    )
    backup_jsonl = data_dir / "benchmark_backup.jsonl"

    tokenizer, char_counts = build_vocab_from_file(train_txt, min_freq=min_freq, max_vocab_size=max_vocab_size)
    vocab_path = data_dir / "vocab.json"
    tokenizer.save(vocab_path)

    xiaohe_index, xiaohe_priors = build_xiaohe_token_index_and_priors(
        tokenizer,
        train_path=train_txt,
        max_calibration_lines=calibration_lines,
    )
    (data_dir / "xiaohe_index.json").write_text(
        json.dumps(xiaohe_index, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / "xiaohe_priors.json").write_text(
        json.dumps(xiaohe_priors, ensure_ascii=False), encoding="utf-8"
    )

    train_stats = pack_to_bin(train_txt, data_dir / "train.bin", tokenizer)
    val_stats = pack_to_bin(val_txt, data_dir / "val.bin", tokenizer)
    oracle_stats = verify_and_fix_benchmark_oracle(bench_jsonl, tokenizer, xiaohe_index, backup_jsonl)

    extra_oracle = None
    if extra_bench_path is not None and extra_bench_path.exists():
        extra_oracle = check_benchmark_oracle_readonly(extra_bench_path, tokenizer, xiaohe_index)

    essay_stats = None
    if essay_path is not None and essay_path.exists():
        essay_stats = extract_essay_phrases(
            essay_path, tokenizer, data_dir / "essay_phrases.json", min_freq=200
        )

    summary = {
        "vocab_size": tokenizer.vocab_size,
        "unique_chars_in_train": len(char_counts),
        "xiaohe_syllables_covered": len(xiaohe_index),
        "xiaohe_total_mappings": sum(len(v) for v in xiaohe_index.values()),
        "train_bin": train_stats,
        "val_bin": val_stats,
        "oracle": oracle_stats,
        "extra_oracle": extra_oracle,
        "essay_phrases": essay_stats,
    }
    (data_dir / "tokenizer_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def rebuild_calibrated_index(
    data_dir: Path = Path("data"),
    max_lines: int = 250_000,
) -> dict:
    """Rebuild data/xiaohe_index.json with corpus calibration and verify 100% oracle."""
    tokenizer = CharTokenizer.load(data_dir / "vocab.json")
    xiaohe_index = build_xiaohe_token_index(
        tokenizer,
        train_path=data_dir / "train.txt",
        max_calibration_lines=max_lines,
    )
    index_path = data_dir / "xiaohe_index.json"
    index_path.write_text(json.dumps(xiaohe_index, ensure_ascii=False), encoding="utf-8")

    bench_path = data_dir / "benchmark_200.jsonl"
    entries = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = 0
    failures = []
    for entry in entries:
        if _check_entry_oracle(entry, tokenizer, xiaohe_index):
            passed += 1
        else:
            missing = [
                (ch, syl)
                for ch, syl in zip(entry["target"], entry["syllables"])
                if tokenizer.stoi.get(ch, tokenizer.unk_id) not in xiaohe_index.get(syl, ())
            ]
            failures.append({"id": entry["id"], "target": entry["target"], "missing": missing})

    return {
        "xiaohe_syllables_covered": len(xiaohe_index),
        "xiaohe_total_mappings": sum(len(v) for v in xiaohe_index.values()),
        "benchmark_passed": passed,
        "benchmark_total": len(entries),
        "oracle_accuracy": passed / max(1, len(entries)),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build char vocab, xiaohe index, and uint16 .bin splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--min-freq", type=int, default=5)
    parser.add_argument("--max-vocab-size", type=int, default=8192)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--calibration-lines", type=int, default=500_000)
    parser.add_argument("--essay-path", type=Path, default=None)
    parser.add_argument("--extra-bench", type=Path, default=None)
    args = parser.parse_args()

    if args.rebuild_index:
        report = rebuild_calibrated_index(args.data_dir, max_lines=args.calibration_lines)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    summary = run_tokenizer_pipeline(
        args.data_dir,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
        calibration_lines=args.calibration_lines,
        essay_path=args.essay_path,
        extra_bench_path=args.extra_bench,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
