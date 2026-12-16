"""Unit tests for zh-TW data cleaning and compact character tokenizer."""

from pathlib import Path

from rimex.data_prep import clean_segment, extract_segments_from_doc, is_pure_taiwan_traditional
from rimex.tokenizer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    CharTokenizer,
    build_vocab_from_file,
    build_xiaohe_token_index,
)


def test_is_pure_taiwan_traditional() -> None:
    assert is_pure_taiwan_traditional("沒有哦會補齊，台灣網路軟體品質不錯！")
    assert not is_pure_taiwan_traditional("这是一个简体中文句子，我们来看看")
    assert not is_pure_taiwan_traditional("佢嘅電腦唔喺度，冇辦法")


def test_clean_segment_and_ptt_extraction() -> None:
    raw_ptt = (
        "作者: testuser (測試) 看板: Gossiping 標題: [問卦] 測試時間: Mon Jan 1 12:00:00 2024\n"
        "內文:\n"
        "※ 引述《foo》之銘言：\n"
        ": 這行是引述應該被跳過\n"
        "今天天氣真好，大家出門記得多喝水喔！ https://example.com/abc\n"
        "推 abc123: 我等一下要去倒垃圾 01/01 12:05\n"
        "--\n"
        "※ 發信站: 批踢踢實業坊(ptt.cc), 來自: 1.2.3.4\n"
    )
    segs = extract_segments_from_doc(raw_ptt, is_ptt=True, min_len=6, max_len=180)
    assert any("今天天氣真好" in s and "https://" not in s for s in segs)
    assert any("我等一下要去倒垃圾" in s and "abc123" not in s and "01/01" not in s for s in segs)
    assert not any("引述" in s or "批踢踢" in s for s in segs)

    assert clean_segment("http://abc.com 12345") is None
    assert clean_segment("這段話簡直太神奇了，完全符合台灣繁體中文。") is not None


def test_char_tokenizer_and_xiaohe_index(tmp_path: Path) -> None:
    train_txt = tmp_path / "train.txt"
    lines = ["沒有哦會補齊，今天天氣真好。\n"] * 6
    train_txt.write_text("".join(lines), encoding="utf-8")

    tok, counts = build_vocab_from_file(train_txt, min_freq=5, max_vocab_size=8192)
    assert tok.pad_id == PAD_ID
    assert tok.bos_id == BOS_ID
    assert tok.eos_id == EOS_ID
    assert tok.unk_id == UNK_ID
    assert tok.vocab_size <= 8192
    assert counts["沒"] == 6

    ids = tok.encode("沒有哦", add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert tok.decode(ids, skip_special=True) == "沒有哦"

    vocab_path = tmp_path / "vocab.json"
    tok.save(vocab_path)
    loaded = CharTokenizer.load(vocab_path)
    assert loaded.itos == tok.itos

    xindex = build_xiaohe_token_index(loaded)
    assert loaded.stoi["沒"] in xindex["mw"]
    assert loaded.stoi["哦"] in xindex["oo"]
