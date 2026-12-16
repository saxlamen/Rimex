"""Tests for src/rimex/v2_assets_ext.py (toned Xiaohe index & 8k English wordlist)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct

from rimex.shuangpin import is_valid_xiaohe
from rimex.v2_assets_ext import (
    build_english_wordlist,
    build_toned_xiaohe_index,
    serialize_english_wordlist_binary,
    serialize_toned_xiaohe_index,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = ROOT / "data_v2" / "vocab.json"
TRAIN_PATH = ROOT / "data_v2" / "train.txt"
HAN_CHAR_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]$")


def test_taiwan_tone_overrides_on_mini_vocab():
    chars = list("垃圾星期品質頭髮企業研究因為和誰喔欸大姊步驟發酵括號骰子堤防攜帶很熟目的的確慢慢地你我他")
    vocab = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + chars
    char_to_id = {ch: idx for idx, ch in enumerate(vocab)}

    idx = build_toned_xiaohe_index(vocab)

    expected_pairs = [
        ("垃", "le", 4),
        ("圾", "se", 4),
        ("星", "xk", 1),
        ("期", "qi", 2),
        ("品", "pb", 3),
        ("質", "vi", 2),
        ("頭", "tz", 2),
        ("髮", "fa", 3),
        ("企", "qi", 4),
        ("業", "ye", 4),
        ("研", "yj", 2),
        ("究", "jq", 4),
        ("因", "yb", 1),
        ("為", "ww", 4),
        ("和", "hj", 4),
        ("和", "he", 2),
        ("誰", "uw", 2),
        ("喔", "oo", 1),
        ("喔", "oo", 4),
        ("欸", "ei", 2),
        ("欸", "ei", 4),
        ("姊", "jp", 3),
        ("步", "bu", 4),
        ("驟", "zz", 4),
        ("發", "fa", 1),
        ("酵", "xn", 4),
        ("括", "gx", 1),
        ("號", "hc", 4),
        ("骰", "ud", 3),
        ("子", "zi", 5),
        ("堤", "ti", 2),
        ("防", "fh", 2),
        ("攜", "xi", 1),
        ("帶", "dd", 4),
        ("熟", "uz", 2),
        ("的", "di", 4),
        ("的", "di", 2),
        ("的", "de", 5),
        ("地", "de", 5),
        ("地", "di", 4),
    ]

    for ch, code, tone in expected_pairs:
        tok_id = char_to_id[ch]
        assert (code, tone) in idx, f"Missing ({code}, {tone}) for {ch}"
        assert tok_id in idx[(code, tone)], f"Token {ch} ({tok_id}) missing from ({code}, {tone})"

    # Binary serialization check
    blob = serialize_toned_xiaohe_index(idx)
    (entry_count,) = struct.unpack_from("<I", blob, 0)
    assert entry_count == len(idx)


def test_full_vocab_toned_xiaohe_coverage():
    assert VOCAB_PATH.is_file(), f"Expected {VOCAB_PATH}"
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["itos"]
    han_ids = {i for i, tok in enumerate(vocab) if HAN_CHAR_RE.match(tok)}
    assert len(han_ids) > 6000

    idx = build_toned_xiaohe_index(
        vocab,
        train_sample_path=TRAIN_PATH if TRAIN_PATH.is_file() else None,
        max_sample_lines=20_000,
    )
    assert len(idx) > 1000

    covered_ids: set[int] = set()
    for (code, tone), tok_ids in idx.items():
        assert is_valid_xiaohe(code)
        assert 1 <= tone <= 5
        assert len(tok_ids) > 0
        covered_ids.update(tok_ids)

    missing = han_ids - covered_ids
    assert not missing, f"{len(missing)} Han chars missing from toned index: {[vocab[i] for i in list(missing)[:10]]}"


def test_build_english_wordlist_8000_and_binary():
    entries = build_english_wordlist(
        target_size=8000,
        train_sample_path=TRAIN_PATH if TRAIN_PATH.is_file() else None,
        max_corpus_lines=50_000,
    )
    assert len(entries) == 8000

    # Verify strict lowercase sort order and valid u16 weights
    lowers = [w.lower() for w, _ in entries]
    assert lowers == sorted(lowers)
    assert len(set(lowers)) == len(lowers)
    for w, freq in entries:
        assert w.isascii() and len(w) >= 1
        assert 1 <= freq <= 65535

    by_lower = {w.lower(): (w, freq) for w, freq in entries}
    for expected in ("API", "GitHub", "macOS", "iOS", "LINE", "TypeScript", "Python", "Rust", "Docker", "OK"):
        assert expected.lower() in by_lower
        assert by_lower[expected.lower()][0] == expected

    # Verify binary serialization matches EnglishEngine::from_binary layout
    blob = serialize_english_wordlist_binary(entries)
    (count,) = struct.unpack_from("<I", blob, 0)
    assert count == len(entries)
    off = 4
    decoded = []
    for _ in range(count):
        length = blob[off]
        (freq,) = struct.unpack_from("<H", blob, off + 1)
        off += 3
        word = blob[off : off + length].decode("ascii")
        off += length
        decoded.append((word, freq))
    assert off == len(blob)
    assert decoded == entries
