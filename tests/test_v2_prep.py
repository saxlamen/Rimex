"""Unit tests for v2 xiaohe_priors calibration and Rime essay_phrases extraction."""

import json
from pathlib import Path

from rimex.lexicon import build_calibrated_xiaohe_index_and_priors
from rimex.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, CharTokenizer, extract_essay_phrases


def test_calibrated_priors_penalize_rare_ghost_readings_but_keep_taiwan_variants() -> None:
    vocab = "企鵝沒有哦喔和誰垃圾長大很長"
    lines = [
        "沒有哦",
        "沒有喔",
        "週末看企鵝",
        "我和你一起去",
        "誰知道這件事",
        "記得倒垃圾",
        "孩子長大了",
        "時間長短不一",
    ] * 25

    index, priors = build_calibrated_xiaohe_index_and_priors(
        vocab, lines, min_ratio=0.01, min_count=5, max_lines=500
    )

    # Under 'ee': 鵝 is 0.0 while secondary reading 哦->ee is strongly penalized
    assert "鵝" in index["ee"]
    assert priors["ee"]["鵝"] == 0.0
    assert priors["ee"]["哦"] <= -3.0
    assert priors["oo"]["哦"] == 0.0

    # Equal-preferred Taiwan readings stay at 0.0
    assert priors["he"]["和"] == 0.0
    assert priors["hj"]["和"] == 0.0
    assert priors["uw"]["誰"] == 0.0
    assert priors["uv"]["誰"] == 0.0
    assert priors["le"]["垃"] == 0.0
    assert priors["la"]["垃"] == 0.0
    assert priors["se"]["圾"] == 0.0
    assert priors["ji"]["圾"] == 0.0

    # Balanced modern polyphones stay near 0.0
    assert priors["vh"]["長"] == 0.0
    assert -1.5 <= priors["ih"]["長"] <= 0.0


def test_extract_essay_phrases_filters_and_normalizes(tmp_path: Path) -> None:
    essay = tmp_path / "essay.txt"
    essay.write_text(
        "企鵝\t1200\n"
        "補齊\t800\n"
        "太少\t50\n"
        "一\t99999\n"
        "五個字以上\t9999\n"
        "簡体字\t5000\n"
        "冇嘢\t5000\n"
        "缺字詞\t5000\n",
        encoding="utf-8",
    )
    itos = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + list("企鵝補齊太少五個字以上")
    tok = CharTokenizer(itos)
    out = tmp_path / "essay_phrases.json"

    stats = extract_essay_phrases(essay, tok, out, min_freq=200)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert stats["phrase_count"] == 2
    assert data["企鵝"] == 1.0
    assert 0.0 < data["補齊"] < 1.0
    assert "太少" not in data
    assert "一" not in data
    assert "五個字以上" not in data
    assert "簡体字" not in data
    assert "冇嘢" not in data
    assert "缺字詞" not in data
