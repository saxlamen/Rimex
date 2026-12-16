"""Tests for curated Taiwan local entities & everyday lexicon (`src/rimex/tw_entities.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import re

from rimex.tw_entities import (
    DEFAULT_ENTITY_WEIGHT,
    get_taiwan_entities,
    merge_taiwan_entities,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = ROOT / "data_v2" / "vocab.json"
HAN_2_TO_4_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]{2,4}$")


def test_taiwan_entities_clean_and_substantial():
    entities = get_taiwan_entities()
    assert len(entities) >= 450
    for phrase, w in entities.items():
        assert HAN_2_TO_4_RE.match(phrase), f"Invalid entity format: {phrase!r}"
        assert w == DEFAULT_ENTITY_WEIGHT

    for required in (
        "台積電", "聯發科", "鹹酥雞", "好市多", "鼎泰豐", "忠孝復興",
        "雲端發票", "小鶴雙拼", "悠遊卡", "五十嵐", "珍奶", "滷肉飯",
        "北投", "竹北", "左營", "礁溪", "高鐵", "全聯", "星巴克", "路易莎",
    ):
        assert required in entities, f"Missing required Taiwan entity: {required}"


def test_merge_preserves_higher_weights_and_vocab_filters():
    base = {"台灣": 0.95, "小城": 0.60}
    vocab_chars = set("台灣小城台積電")
    merged, changed = merge_taiwan_entities(base, vocab_chars=vocab_chars, weight=0.78)
    assert merged["台灣"] == 0.95
    assert merged["台積電"] == 0.78
    assert "鼎泰豐" not in merged
    assert changed >= 1


def test_taiwan_entities_covered_by_v2_vocab():
    if not VOCAB_PATH.is_file():
        return
    vocab_chars = set(json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["itos"])
    entities = get_taiwan_entities()
    covered = sum(1 for p in entities if all(ch in vocab_chars for ch in p))
    assert covered / len(entities) >= 0.98
