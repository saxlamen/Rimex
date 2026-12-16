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


def test_taiwan_pronunciation_fixes_and_secondary_priors() -> None:
    vocab = "大姊打字目的的確第一我的括號發酵步驟骰子攜帶很熟堤防"
    lines = [
        "我想練習打字",
        "大姊回來了",
        "我的目的很明確",
        "這的確是真的",
        "今天是第一天",
        "刮括號發酵步驟骰子攜帶很熟堤防",
    ] * 25

    index, priors = build_calibrated_xiaohe_index_and_priors(
        vocab, lines, min_ratio=0.01, min_count=5, max_lines=500
    )

    assert "姊" in index["jp"] and "姊" in index["zi"]
    assert priors["jp"]["姊"] == 0.0
    assert priors["zi"]["姊"] == -4.0

    assert "的" in index["de"] and "的" in index["di"]
    assert priors["di"]["的"] == -3.0

    assert "括" in index["gx"] and priors["gx"]["括"] == 0.0
    assert "酵" in index["xn"] and priors["xn"]["酵"] == 0.0
    assert "驟" in index["zz"] and priors["zz"]["驟"] == 0.0
    assert "骰" in index["ud"] and priors["ud"]["骰"] == 0.0
    assert "熟" in index["uz"] and priors["uz"]["熟"] == 0.0
    assert "攜" in index["xi"] and priors["xi"]["攜"] == 0.0
    assert "堤" in index["ti"] and priors["ti"]["堤"] == 0.0


def test_simplified_only_filter_has_no_traditional_chars() -> None:
    from opencc import OpenCC
    from rimex.data_prep import _SIMPLIFIED_ONLY_CHARS

    cc = OpenCC("s2t")
    false_positives = [ch for ch in sorted(_SIMPLIFIED_ONLY_CHARS) if cc.convert(ch) == ch]
    assert false_positives == [], f"Traditional chars found in _SIMPLIFIED_ONLY_CHARS: {false_positives}"


def test_v2_vocab_covers_restored_and_top_traditional_chars() -> None:
    from opencc import OpenCC

    vocab_path = Path("data_v2/vocab.json")
    index_path = Path("data_v2/xiaohe_index.json")
    essay_path = Path("data_v2/essay_phrases.json")
    if not vocab_path.exists() or not index_path.exists():
        return

    tok = CharTokenizer.load(vocab_path)
    xindex = json.loads(index_path.read_text(encoding="utf-8"))
    restored = {
        "收": "uz",
        "整": "vg",
        "效": "xn",
        "店": "dm",
        "播": "bo",
        "操": "cc",
        "搜": "sz",
    }
    for ch, code in restored.items():
        assert ch in tok.stoi, f"Missing restored char {ch} in vocab.json"
        tid = tok.stoi[ch]
        assert tid in xindex.get(code, []), f"Missing {ch} under xiaohe code {code}"

    # Verify top-3000 essay Traditional Han chars have near-complete coverage (no accidental dropouts).
    if essay_path.exists():
        from collections import Counter
        phrases = json.loads(essay_path.read_text(encoding="utf-8"))
        cc = OpenCC("s2t")
        char_scores: Counter[str] = Counter()
        for p, w in phrases.items():
            for ch in p:
                char_scores[ch] += w
        top_chars = [ch for ch, _ in char_scores.most_common(3000) if cc.convert(ch) == ch]
        missing = [ch for ch in top_chars if ch not in tok.stoi]
        assert len(missing) <= 20, f"Unexpectedly missing top Traditional chars: {missing[:30]}"
