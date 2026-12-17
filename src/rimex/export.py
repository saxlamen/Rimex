"""Binary model quantization (RMX1 Q8_0/Q4_0) and asset packing (RMXA) for Rimex."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Optional

import numpy as np
import torch

from rimex.data_prep import _SIMPLIFIED_ONLY_CHARS, is_simplified_only_char
from rimex.decoder import BeamSearchDecoder
from rimex.model import RimexConfig, RimexLM
from rimex.shuangpin import pinyin_to_xiaohe
from rimex.tokenizer import CharTokenizer
from rimex.tw_entities import merge_taiwan_entities
from rimex.v2_assets_ext import (
    build_english_wordlist,
    build_toned_xiaohe_index,
    serialize_english_wordlist_binary,
    serialize_toned_xiaohe_index,
)

RMX1_MAGIC = b"RMX1"
RMX1_VERSION = 1
QUANT_Q8_0 = 1
QUANT_Q4_0_EMB_Q8 = 2
GROUP_SIZE = 32

_RMX1_HEADER_FMT = "<4s11I2f2I"
_RMX1_HEADER_SIZE = struct.calcsize(_RMX1_HEADER_FMT)  # 64 bytes

RMXA_MAGIC = b"RMXA"
RMXA_VERSION = 2
_RMXA_HEADER_FMT = "<4s15I"
_RMXA_HEADER_SIZE = struct.calcsize(_RMXA_HEADER_FMT)  # 64 bytes
_RMXA_V2_DIR_FMT = "<4I"
_RMXA_V2_DIR_SIZE = struct.calcsize(_RMXA_V2_DIR_FMT)  # 16 bytes

_Q8_DTYPE = np.dtype([("scale", "<f2"), ("qs", "i1", (GROUP_SIZE,))])
_Q4_DTYPE = np.dtype([("scale", "<f2"), ("qs", "u1", (GROUP_SIZE // 2,))])


def quantize_q8_0(tensor: torch.Tensor, group_size: int = GROUP_SIZE) -> bytes:
    """Quantize a 2D tensor [out, in] into group-32 Q8_0 blocks (34 bytes/block)."""
    arr = tensor.detach().to(torch.float32).cpu().numpy()
    if arr.ndim != 2 or arr.shape[1] % group_size != 0:
        raise ValueError(f"Q8_0 requires 2D tensor with cols % {group_size} == 0, got {arr.shape}")

    blocks = arr.reshape(-1, group_size)
    max_abs = np.abs(blocks).max(axis=1, keepdims=True)
    scales_f16 = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    qs = np.zeros_like(blocks, dtype=np.int8)
    nonzero = scales_f32[:, 0] > 0.0
    if np.any(nonzero):
        scaled = np.rint(blocks[nonzero] / scales_f32[nonzero])
        qs[nonzero] = np.clip(scaled, -127, 127).astype(np.int8)

    packed = np.empty(blocks.shape[0], dtype=_Q8_DTYPE)
    packed["scale"] = scales_f16[:, 0]
    packed["qs"] = qs
    return packed.tobytes()


def dequantize_q8_0(data: bytes, shape: tuple[int, int], group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Dequantize group-32 Q8_0 bytes back to a float32 tensor of ``shape``."""
    out_f, in_f = shape
    n_blocks = (out_f * in_f) // group_size
    expected = n_blocks * _Q8_DTYPE.itemsize
    if len(data) != expected:
        raise ValueError(f"Q8_0 buffer size {len(data)} != expected {expected} for {shape}")

    packed = np.frombuffer(data, dtype=_Q8_DTYPE, count=n_blocks)
    scales = packed["scale"].astype(np.float32)[:, None]
    vals = packed["qs"].astype(np.float32) * scales
    return torch.from_numpy(vals.reshape(shape).copy())


def quantize_q4_0(tensor: torch.Tensor, group_size: int = GROUP_SIZE) -> bytes:
    """Quantize a 2D tensor [out, in] into group-32 Q4_0 blocks (18 bytes/block)."""
    arr = tensor.detach().to(torch.float32).cpu().numpy()
    if arr.ndim != 2 or arr.shape[1] % group_size != 0:
        raise ValueError(f"Q4_0 requires 2D tensor with cols % {group_size} == 0, got {arr.shape}")

    blocks = arr.reshape(-1, group_size)
    max_abs = np.abs(blocks).max(axis=1, keepdims=True)
    scales_f16 = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    q = np.zeros_like(blocks, dtype=np.int8)
    nonzero = scales_f32[:, 0] > 0.0
    if np.any(nonzero):
        scaled = np.rint(blocks[nonzero] / scales_f32[nonzero])
        q[nonzero] = np.clip(scaled, -8, 7).astype(np.int8)

    u4 = (q + 8).astype(np.uint8)
    packed_bytes = (u4[:, 0::2] & 0x0F) | ((u4[:, 1::2] & 0x0F) << 4)

    packed = np.empty(blocks.shape[0], dtype=_Q4_DTYPE)
    packed["scale"] = scales_f16[:, 0]
    packed["qs"] = packed_bytes
    return packed.tobytes()


def dequantize_q4_0(data: bytes, shape: tuple[int, int], group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Dequantize group-32 Q4_0 bytes back to a float32 tensor of ``shape``."""
    out_f, in_f = shape
    n_blocks = (out_f * in_f) // group_size
    expected = n_blocks * _Q4_DTYPE.itemsize
    if len(data) != expected:
        raise ValueError(f"Q4_0 buffer size {len(data)} != expected {expected} for {shape}")

    packed = np.frombuffer(data, dtype=_Q4_DTYPE, count=n_blocks)
    scales = packed["scale"].astype(np.float32)[:, None]
    raw = packed["qs"]

    unpacked = np.empty((n_blocks, group_size), dtype=np.float32)
    unpacked[:, 0::2] = (raw & 0x0F).astype(np.int8) - 8
    unpacked[:, 1::2] = ((raw >> 4) & 0x0F).astype(np.int8) - 8
    vals = unpacked * scales
    return torch.from_numpy(vals.reshape(shape).copy())


def _quant_block_bytes(n_elems: int, is_q4: bool, group_size: int = GROUP_SIZE) -> int:
    n_blocks = n_elems // group_size
    return n_blocks * (_Q4_DTYPE.itemsize if is_q4 else _Q8_DTYPE.itemsize)


def export_model_rmx(ckpt_path: Path, out_path: Path, quant_type: int) -> dict:
    """Export a RimexLM checkpoint to ``RMX1`` binary format (Q8_0 or Q4_0_EMB_Q8)."""
    if quant_type not in (QUANT_Q8_0, QUANT_Q4_0_EMB_Q8):
        raise ValueError(f"Unsupported quant_type: {quant_type}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = RimexConfig.from_dict(ckpt["config"])
    model = RimexLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.lm_head.weight = model.tok_emb.weight
    model.eval()

    kv_heads = cfg.n_kv_heads if cfg.n_kv_heads is not None else cfg.n_heads
    header = struct.pack(
        _RMX1_HEADER_FMT,
        RMX1_MAGIC,
        RMX1_VERSION,
        quant_type,
        GROUP_SIZE,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        kv_heads,
        cfg.head_dim,
        cfg.ffn_dim,
        cfg.max_seq_len,
        float(cfg.rope_theta),
        float(cfg.norm_eps),
        0,
        0,
    )
    assert len(header) == 64

    is_q4 = quant_type == QUANT_Q4_0_EMB_Q8
    q_fn = quantize_q4_0 if is_q4 else quantize_q8_0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        # 1. tok_emb.weight always Q8_0
        f.write(quantize_q8_0(model.tok_emb.weight))
        # 2. Transformer layers in fixed order
        for layer in model.layers:
            f.write(layer.attn_norm.weight.detach().to(torch.float32).cpu().numpy().astype("<f4").tobytes())
            f.write(q_fn(layer.attn.wq.weight))
            f.write(q_fn(layer.attn.wk.weight))
            f.write(q_fn(layer.attn.wv.weight))
            f.write(q_fn(layer.attn.wo.weight))
            f.write(layer.ffn_norm.weight.detach().to(torch.float32).cpu().numpy().astype("<f4").tobytes())
            f.write(q_fn(layer.ffn.w_gate.weight))  # w1
            f.write(q_fn(layer.ffn.w_down.weight))  # w2
            f.write(q_fn(layer.ffn.w_up.weight))    # w3
        # 3. Final RMSNorm
        f.write(model.norm.weight.detach().to(torch.float32).cpu().numpy().astype("<f4").tobytes())

    size_bytes = out_path.stat().st_size
    return {
        "out_path": str(out_path),
        "quant_type": "Q8_0" if quant_type == QUANT_Q8_0 else "Q4_0_EMB_Q8",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "n_params": model.num_parameters(unique_only=True),
    }


def load_rmx_to_torch(
    rmx_path: Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[RimexLM, dict]:
    """Read an ``RMX1`` binary file from disk, dequantize weights, and reconstruct ``RimexLM``."""
    raw = rmx_path.read_bytes()
    if len(raw) < _RMX1_HEADER_SIZE:
        raise ValueError(f"File too short for RMX1 header: {len(raw)}")

    fields = struct.unpack(_RMX1_HEADER_FMT, raw[:_RMX1_HEADER_SIZE])
    (
        magic,
        version,
        quant_type,
        group_size,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        ffn_dim,
        max_seq_len,
        rope_theta,
        norm_eps,
        _r0,
        _r1,
    ) = fields

    if magic != RMX1_MAGIC or version != RMX1_VERSION:
        raise ValueError(f"Invalid RMX1 header: magic={magic!r}, version={version}")
    if group_size != GROUP_SIZE:
        raise ValueError(f"Unsupported group_size={group_size}")

    cfg = RimexConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        ffn_dim=ffn_dim,
        max_seq_len=max_seq_len,
        dropout=0.0,
        rope_theta=rope_theta,
        norm_eps=norm_eps,
    )
    model = RimexLM(cfg)
    is_q4 = quant_type == QUANT_Q4_0_EMB_Q8
    dq_fn = dequantize_q4_0 if is_q4 else dequantize_q8_0

    pos = _RMX1_HEADER_SIZE

    def take_norm() -> torch.Tensor:
        nonlocal pos
        n_bytes = d_model * 4
        arr = np.frombuffer(raw[pos : pos + n_bytes], dtype="<f4", count=d_model).copy()
        pos += n_bytes
        return torch.from_numpy(arr)

    def take_matrix(shape: tuple[int, int], force_q8: bool = False) -> torch.Tensor:
        nonlocal pos
        use_q4 = is_q4 and not force_q8
        n_bytes = _quant_block_bytes(shape[0] * shape[1], is_q4=use_q4, group_size=group_size)
        chunk = raw[pos : pos + n_bytes]
        pos += n_bytes
        return dequantize_q8_0(chunk, shape, group_size) if force_q8 else dq_fn(chunk, shape, group_size)

    with torch.no_grad():
        model.tok_emb.weight.copy_(take_matrix((vocab_size, d_model), force_q8=True))
        for layer in model.layers:
            layer.attn_norm.weight.copy_(take_norm())
            layer.attn.wq.weight.copy_(take_matrix((n_heads * head_dim, d_model)))
            layer.attn.wk.weight.copy_(take_matrix((n_kv_heads * head_dim, d_model)))
            layer.attn.wv.weight.copy_(take_matrix((n_kv_heads * head_dim, d_model)))
            layer.attn.wo.weight.copy_(take_matrix((d_model, n_heads * head_dim)))
            layer.ffn_norm.weight.copy_(take_norm())
            layer.ffn.w_gate.weight.copy_(take_matrix((ffn_dim, d_model)))
            layer.ffn.w_down.weight.copy_(take_matrix((d_model, ffn_dim)))
            layer.ffn.w_up.weight.copy_(take_matrix((ffn_dim, d_model)))
        model.norm.weight.copy_(take_norm())
        model.lm_head.weight = model.tok_emb.weight

    if pos != len(raw):
        raise ValueError(f"RMX1 trailing bytes mismatch: parsed {pos} != total {len(raw)}")

    model.to(device=device, dtype=dtype)
    model.eval()
    meta = {
        "quant_type": quant_type,
        "group_size": group_size,
        "config": cfg.to_dict(),
    }
    return model, meta


def _is_rare_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
    )


def build_rare_hanzi_table(
    terra_dict_path: Path,
    vocab_itos: list[str],
) -> dict[str, str]:
    """Parse terra_pinyin.dict.yaml for rare single-Hanzi fallback chars not in vocab."""
    vocab_set = set(vocab_itos)
    # code -> {char: best_sort_key}
    per_code: dict[str, dict[str, tuple[int, int, int]]] = defaultdict(dict)
    in_body = False

    with terra_dict_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if s == "...":
                in_body = True
                continue
            if not in_body or not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            ch = parts[0]
            if len(ch) != 1 or ch in vocab_set or ch in _SIMPLIFIED_ONLY_CHARS:
                continue
            if not _is_rare_cjk_char(ch):
                continue
            # Drop Simplified-preferred glyphs (full ~2,500-glyph set via OpenCC,
            # not just the curated list) so the rare fallback table stays pure
            # Traditional. Vocab chars are already excluded above, so legitimate
            # Traditional variants are never over-killed here.
            if is_simplified_only_char(ch):
                continue

            py = parts[1].strip().split()[0]
            try:
                code = pinyin_to_xiaohe(py)
            except ValueError:
                continue

            weight = 0
            if len(parts) >= 3:
                try:
                    weight = int(float(parts[2].rstrip("%")))
                except ValueError:
                    weight = 0
            cp = ord(ch)
            is_bmp_main = 1 if (0x4E00 <= cp <= 0x9FFF) else 0
            sort_key = (-weight, -is_bmp_main, cp)
            prev = per_code[code].get(ch)
            if prev is None or sort_key < prev:
                per_code[code][ch] = sort_key

    return {
        code: "".join(ch for ch, _ in sorted(char_map.items(), key=lambda item: item[1]))
        for code, char_map in sorted(per_code.items())
    }


def export_assets_rmxa(
    data_dir: Path,
    out_path: Path,
    terra_dict_path: Path = Path("/usr/share/rime-data/terra_pinyin.dict.yaml"),
) -> dict:
    """Pack vocab, calibrated xiaohe index+priors, essay phrases, and rare Hanzi into RMXA."""
    tokenizer = CharTokenizer.load(data_dir / "vocab.json")
    xiaohe_index: dict[str, list[int]] = json.loads(
        (data_dir / "xiaohe_index.json").read_text(encoding="utf-8")
    )
    priors_path = data_dir / "xiaohe_priors.json"
    xiaohe_priors: dict[str, dict[str, float]] = (
        json.loads(priors_path.read_text(encoding="utf-8")) if priors_path.exists() else {}
    )
    essay_path = data_dir / "essay_phrases.json"
    base_phrases: dict[str, float] = (
        json.loads(essay_path.read_text(encoding="utf-8")) if essay_path.exists() else {}
    )
    essay_phrases, tw_entities_merged = merge_taiwan_entities(
        base_phrases, vocab_chars=set(tokenizer.itos)
    )

    # Section 1: Vocab Table
    vocab_offsets = [0]
    vocab_chunks: list[bytes] = []
    cur = 0
    for tok_str in tokenizer.itos:
        b = tok_str.encode("utf-8")
        vocab_chunks.append(b)
        cur += len(b)
        vocab_offsets.append(cur)
    sec1_bytes = (
        np.asarray(vocab_offsets, dtype="<u4").tobytes() + b"".join(vocab_chunks)
    )

    # Section 2: Xiaohe Index + Priors
    sorted_codes = sorted(xiaohe_index.keys())
    code_records: list[bytes] = []
    entry_records: list[bytes] = []
    entry_cursor = 0
    for code in sorted_codes:
        tids = xiaohe_index[code]
        code_bytes = code.encode("ascii")
        assert len(code_bytes) == 2
        code_records.append(struct.pack("<2sHII", code_bytes, 0, entry_cursor, len(tids)))
        code_priors = xiaohe_priors.get(code, {})
        for tid in tids:
            prior = float(code_priors.get(str(tid), 0.0))
            entry_records.append(struct.pack("<HHf", tid, 0, prior))
        entry_cursor += len(tids)
    sec2_bytes = b"".join(code_records) + b"".join(entry_records)

    # Section 3: Rime essay.txt 2-4 char phrase table (sorted by UTF-8 bytes)
    sorted_phrases = sorted(
        ((p.encode("utf-8"), w) for p, w in essay_phrases.items()),
        key=lambda item: item[0],
    )
    phrase_offsets = [0]
    phrase_weights: list[int] = []
    phrase_blobs: list[bytes] = []
    p_cur = 0
    for pb, w in sorted_phrases:
        phrase_blobs.append(pb)
        p_cur += len(pb)
        phrase_offsets.append(p_cur)
        phrase_weights.append(int(min(65535, max(0, round(w * 65535.0)))))
    sec3_bytes = (
        np.asarray(phrase_offsets, dtype="<u4").tobytes()
        + np.asarray(phrase_weights, dtype="<u2").tobytes()
        + b"".join(phrase_blobs)
    )

    # Section 4: Rare-Hanzi Fallback Table
    rare_table = build_rare_hanzi_table(terra_dict_path, tokenizer.itos)
    rare_code_records: list[bytes] = []
    rare_blobs: list[bytes] = []
    r_cur = 0
    rare_char_count = 0
    for code, chars_str in sorted(rare_table.items()):
        rb = chars_str.encode("utf-8")
        rare_char_count += len(chars_str)
        rare_code_records.append(struct.pack("<2sHII", code.encode("ascii"), 0, r_cur, len(rb)))
        rare_blobs.append(rb)
        r_cur += len(rb)
    sec4_bytes = b"".join(rare_code_records) + b"".join(rare_blobs)

    # Section 5 & 6 (RMXA v2): Toned Xiaohe Index (for Zhuyin) + 8,000-word English Binary Dict
    train_txt_path = data_dir / "train.txt"
    toned_index = build_toned_xiaohe_index(
        tokenizer.itos,
        train_sample_path=train_txt_path if train_txt_path.exists() else None,
        max_sample_lines=150_000,
    )
    sec5_bytes = serialize_toned_xiaohe_index(toned_index)

    en_entries = build_english_wordlist(
        target_size=8000,
        train_sample_path=train_txt_path if train_txt_path.exists() else None,
        max_corpus_lines=150_000,
    )
    sec6_bytes = serialize_english_wordlist_binary(en_entries)

    sec1_off = _RMXA_HEADER_SIZE
    sec2_off = sec1_off + len(sec1_bytes)
    sec3_off = sec2_off + len(sec2_bytes)
    sec4_off = sec3_off + len(sec3_bytes)
    ext_off = sec4_off + len(sec4_bytes)
    sec5_off = ext_off + _RMXA_V2_DIR_SIZE
    sec6_off = sec5_off + len(sec5_bytes)

    header = struct.pack(
        _RMXA_HEADER_FMT,
        RMXA_MAGIC,
        RMXA_VERSION,
        tokenizer.vocab_size,
        len(sorted_codes),
        entry_cursor,
        len(sorted_phrases),
        len(rare_table),
        sec1_off,
        sec2_off,
        sec3_off,
        sec4_off,
        len(sec1_bytes),
        len(sec2_bytes),
        len(sec3_bytes),
        len(sec4_bytes),
        ext_off,
    )
    v2_dir = struct.pack(_RMXA_V2_DIR_FMT, sec5_off, len(sec5_bytes), sec6_off, len(sec6_bytes))
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(sec1_bytes)
        f.write(sec2_bytes)
        f.write(sec3_bytes)
        f.write(sec4_bytes)
        f.write(v2_dir)
        f.write(sec5_bytes)
        f.write(sec6_bytes)

    return {
        "out_path": str(out_path),
        "version": RMXA_VERSION,
        "total_bytes": out_path.stat().st_size,
        "total_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        "vocab_size": tokenizer.vocab_size,
        "n_xiaohe_codes": len(sorted_codes),
        "n_xiaohe_entries": entry_cursor,
        "n_phrases": len(sorted_phrases),
        "n_tw_entities_merged": tw_entities_merged,
        "n_rare_codes": len(rare_table),
        "n_rare_chars": rare_char_count,
        "n_toned_buckets": len(toned_index),
        "n_english_words": len(en_entries),
        "section_bytes": {
            "header": _RMXA_HEADER_SIZE,
            "sec1_vocab": len(sec1_bytes),
            "sec2_xiaohe_index_priors": len(sec2_bytes),
            "sec3_essay_phrases": len(sec3_bytes),
            "sec4_rare_hanzi": len(sec4_bytes),
            "sec5_toned_index": len(sec5_bytes),
            "sec6_english_dict": len(sec6_bytes),
        },
    }


@dataclass
class RmxAssets:
    vocab_itos: list[str]
    xiaohe_index: dict[str, list[int]]
    xiaohe_priors: dict[str, dict[int, float]]
    essay_phrases: dict[str, float]
    rare_hanzi: dict[str, str]
    _phrase_offsets: np.ndarray
    _phrase_weights: np.ndarray
    _phrase_blob: bytes
    toned_index: dict[tuple[str, int], list[int]] = None  # type: ignore[assignment]
    english_words: list[tuple[str, int]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.toned_index is None:
            self.toned_index = {}
        if self.english_words is None:
            self.english_words = []

    def lookup_phrase_binary(self, phrase: str) -> Optional[float]:
        """Zero-allocation style binary search directly on sorted Section 3 UTF-8 bytes."""
        target = phrase.encode("utf-8")
        n = len(self._phrase_weights)
        lo, hi = 0, n
        offsets = self._phrase_offsets
        blob = self._phrase_blob
        while lo < hi:
            mid = (lo + hi) // 2
            slice_b = blob[int(offsets[mid]) : int(offsets[mid + 1])]
            if slice_b < target:
                lo = mid + 1
            elif slice_b > target:
                hi = mid
            else:
                return round(float(self._phrase_weights[mid]) / 65535.0, 4)
        return None


def load_assets_rmxa(rmxa_path: Path) -> RmxAssets:
    """Load an ``RMXA`` binary asset bundle from disk."""
    raw = rmxa_path.read_bytes()
    fields = struct.unpack(_RMXA_HEADER_FMT, raw[:_RMXA_HEADER_SIZE])
    (
        magic,
        version,
        vocab_size,
        n_codes,
        n_entries,
        n_phrases,
        n_rare,
        sec1_off,
        sec2_off,
        sec3_off,
        sec4_off,
        sec1_len,
        sec2_len,
        sec3_len,
        sec4_len,
        ext_off,
    ) = fields
    if magic != RMXA_MAGIC or version not in (1, 2):
        raise ValueError(f"Invalid RMXA header: magic={magic!r}, version={version}")

    # Section 1: Vocab
    sec1 = raw[sec1_off : sec1_off + sec1_len]
    v_off_bytes = (vocab_size + 1) * 4
    v_offsets = np.frombuffer(sec1[:v_off_bytes], dtype="<u4", count=vocab_size + 1)
    v_blob = sec1[v_off_bytes:]
    vocab_itos = [
        v_blob[int(v_offsets[i]) : int(v_offsets[i + 1])].decode("utf-8")
        for i in range(vocab_size)
    ]

    # Section 2: Xiaohe Index + Priors
    sec2 = raw[sec2_off : sec2_off + sec2_len]
    c_bytes = n_codes * 12
    e_sec = sec2[c_bytes:]
    xiaohe_index: dict[str, list[int]] = {}
    xiaohe_priors: dict[str, dict[int, float]] = {}
    for i in range(n_codes):
        code_b, _pad, start_idx, count = struct.unpack_from("<2sHII", sec2, i * 12)
        code = code_b.decode("ascii")
        tids: list[int] = []
        pmap: dict[int, float] = {}
        for j in range(start_idx, start_idx + count):
            tid, _ep, prior = struct.unpack_from("<HHf", e_sec, j * 8)
            tids.append(tid)
            pmap[tid] = prior
        xiaohe_index[code] = tids
        xiaohe_priors[code] = pmap

    # Section 3: Essay Phrases
    sec3 = raw[sec3_off : sec3_off + sec3_len]
    p_off_bytes = (n_phrases + 1) * 4
    p_w_bytes = n_phrases * 2
    p_offsets = np.frombuffer(sec3[:p_off_bytes], dtype="<u4", count=n_phrases + 1).copy()
    p_weights = np.frombuffer(sec3[p_off_bytes : p_off_bytes + p_w_bytes], dtype="<u2", count=n_phrases).copy()
    p_blob = sec3[p_off_bytes + p_w_bytes :]
    essay_phrases = {
        p_blob[int(p_offsets[i]) : int(p_offsets[i + 1])].decode("utf-8"): round(
            float(p_weights[i]) / 65535.0, 4
        )
        for i in range(n_phrases)
    }

    # Section 4: Rare Hanzi
    sec4 = raw[sec4_off : sec4_off + sec4_len]
    r_bytes = n_rare * 12
    r_blob = sec4[r_bytes:]
    rare_hanzi: dict[str, str] = {}
    for i in range(n_rare):
        code_b, _pad, byte_off, byte_len = struct.unpack_from("<2sHII", sec4, i * 12)
        rare_hanzi[code_b.decode("ascii")] = r_blob[byte_off : byte_off + byte_len].decode("utf-8")

    # Section 5 & 6 (optional v2 extension)
    toned_index: dict[tuple[str, int], list[int]] = {}
    english_words: list[tuple[str, int]] = []
    if version >= 2 and ext_off > 0 and ext_off + _RMXA_V2_DIR_SIZE <= len(raw):
        sec5_off, sec5_len, sec6_off, sec6_len = struct.unpack_from(_RMXA_V2_DIR_FMT, raw, ext_off)
        if sec5_len >= 4 and sec5_off + sec5_len <= len(raw):
            sec5 = raw[sec5_off : sec5_off + sec5_len]
            n_toned = struct.unpack_from("<I", sec5, 0)[0]
            pos = 4
            for _ in range(n_toned):
                code_b = sec5[pos : pos + 2].decode("ascii")
                tone = sec5[pos + 2]
                t_cnt = struct.unpack_from("<H", sec5, pos + 3)[0]
                pos += 5
                tids = list(struct.unpack_from(f"<{t_cnt}I", sec5, pos))
                pos += t_cnt * 4
                toned_index[(code_b, tone)] = tids
        if sec6_len >= 4 and sec6_off + sec6_len <= len(raw):
            sec6 = raw[sec6_off : sec6_off + sec6_len]
            n_en = struct.unpack_from("<I", sec6, 0)[0]
            pos = 4
            for _ in range(n_en):
                wlen = sec6[pos]
                freq = struct.unpack_from("<H", sec6, pos + 1)[0]
                pos += 3
                word = sec6[pos : pos + wlen].decode("ascii")
                pos += wlen
                english_words.append((word, freq))

    return RmxAssets(
        vocab_itos=vocab_itos,
        xiaohe_index=xiaohe_index,
        xiaohe_priors=xiaohe_priors,
        essay_phrases=essay_phrases,
        rare_hanzi=rare_hanzi,
        _phrase_offsets=p_offsets,
        _phrase_weights=p_weights,
        _phrase_blob=p_blob,
        toned_index=toned_index,
        english_words=english_words,
    )


def export_golden_vectors(
    assets_path: Path,
    model_paths: dict[str, Path],
    out_path: Path,
) -> dict:
    """Export deterministic golden test vectors (logits checksum + top-5) from Q8_0 .rmx files."""
    assets = load_assets_rmxa(assets_path)
    tok = CharTokenizer(assets.vocab_itos)

    cases = [
        {"id": 0, "context": "", "keys": "mwyzoohvbuqi"},
        {"id": 1, "context": "", "keys": "vzmoxlqudswuyrkjqiee"},
        {"id": 2, "context": "", "keys": "jbtmtmqihfhc"},
        {"id": 3, "context": "下班之後，", "keys": "womfqumdyibwvfndba"},
        {"id": 4, "context": "", "keys": "vegeulpbuurufaicuyuz"},
    ]

    payload: dict = {"cases": cases, "models": {}}
    for label, rmx_path in model_paths.items():
        model, meta = load_rmx_to_torch(rmx_path, device="cpu", dtype=torch.float32)
        dec = BeamSearchDecoder(
            model,
            tok,
            assets.xiaohe_index,
            char_preferences={"喔": 2.0},
            xiaohe_priors=assets.xiaohe_priors,
            prior_weight=0.6,
            essay_phrases=assets.essay_phrases,
            lexicon_weight=0.4,
            device="cpu",
        )
        model_out = []
        for c in cases:
            ctx_ids = tok.encode(c["context"], add_bos=False, add_eos=False)
            prefix = torch.tensor([[tok.bos_id] + ctx_ids], dtype=torch.long)
            with torch.inference_mode():
                logits, _ = model(prefix, use_cache=False)
            last_logits = logits[0, -1, :].float()
            logits_sum = float(last_logits.sum().item())
            logits_l2 = float(last_logits.norm().item())
            top5_tok_ids = torch.topk(last_logits, k=5).indices.tolist()

            cands = dec.decode(c["keys"], context_text=c["context"], beam_size=12, top_k=5)
            model_out.append(
                {
                    "id": c["id"],
                    "prefix_ids": prefix[0].tolist(),
                    "last_logits_sum": round(logits_sum, 4),
                    "last_logits_l2": round(logits_l2, 4),
                    "last_logits_top5_ids": top5_tok_ids,
                    "top5_candidates": [
                        {"text": cand.text, "score": round(cand.score, 4)} for cand in cands
                    ],
                }
            )
        payload["models"][label] = {"rmx_path": str(rmx_path), "meta": meta, "outputs": model_out}

    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RMX1 models, RMXA assets, and golden vectors.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_v2"))
    parser.add_argument("--exports-dir", type=Path, default=Path("exports"))
    parser.add_argument("--ckpt-8m", type=Path, default=Path("checkpoints/rimex_8m_gqa_best.pt"))
    parser.add_argument("--ckpt-26m", type=Path, default=Path("checkpoints/rimex_26m_v2_best.pt"))
    args = parser.parse_args()

    args.exports_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"models": {}, "assets": {}, "golden": {}}

    models_to_export = [
        ("rimex_8m_q8", args.ckpt_8m, args.exports_dir / "rimex_8m_q8.rmx", QUANT_Q8_0),
        ("rimex_8m_q4", args.ckpt_8m, args.exports_dir / "rimex_8m_q4.rmx", QUANT_Q4_0_EMB_Q8),
        ("rimex_26m_q8", args.ckpt_26m, args.exports_dir / "rimex_26m_q8.rmx", QUANT_Q8_0),
        ("rimex_26m_q4", args.ckpt_26m, args.exports_dir / "rimex_26m_q4.rmx", QUANT_Q4_0_EMB_Q8),
    ]
    for label, ckpt, out_p, qtype in models_to_export:
        if ckpt.exists():
            report["models"][label] = export_model_rmx(ckpt, out_p, qtype)

    assets_path = args.exports_dir / "assets.rmx"
    report["assets"] = export_assets_rmxa(args.data_dir, assets_path)

    golden_models = {
        k: args.exports_dir / f"{k}.rmx"
        for k in ("rimex_8m_q8", "rimex_26m_q8")
        if (args.exports_dir / f"{k}.rmx").exists()
    }
    if golden_models:
        export_golden_vectors(assets_path, golden_models, args.exports_dir / "golden_vectors.json")
        report["golden"]["path"] = str(args.exports_dir / "golden_vectors.json")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
