"""Comprehensive unit tests for Xiaohe Shuangpin engine and Taiwan lexicon."""

import pytest

from rimex.lexicon import build_xiaohe_char_index, get_char_xiaohe_codes, text_to_xiaohe
from rimex.shuangpin import (
    VALID_PINYINS,
    get_adjacent_key_variants,
    is_valid_xiaohe,
    pinyin_to_xiaohe,
    segment_xiaohe,
    xiaohe_to_pinyins,
)


def test_canonical_sentence_mwyzoohvbuqi() -> None:
    text = "沒有哦會補齊"
    chars, codes = text_to_xiaohe(text)
    assert chars == list(text)
    assert codes == ["mw", "yz", "oo", "hv", "bu", "qi"]
    assert "".join(codes) == "mwyzoohvbuqi"

    segmented = segment_xiaohe("mwyzoohvbuqi", strict=True)
    assert segmented == codes

    index = build_xiaohe_char_index(text)
    for ch, code in zip(chars, segmented):
        assert ch in index[code]


def test_zero_initials() -> None:
    expected = {
        "a": "aa",
        "o": "oo",
        "e": "ee",
        "ai": "ai",
        "ei": "ei",
        "ao": "ao",
        "ou": "ou",
        "an": "an",
        "en": "en",
        "er": "er",
        "ang": "ah",
        "eng": "eg",
    }
    for py, code in expected.items():
        assert pinyin_to_xiaohe(py) == code
        assert is_valid_xiaohe(code)
        assert xiaohe_to_pinyins(code) == [py]


def test_lv_nv_and_umlaut_handling() -> None:
    assert pinyin_to_xiaohe("lv") == "lv"
    assert pinyin_to_xiaohe("nv") == "nv"
    assert pinyin_to_xiaohe("lve") == "lt"
    assert pinyin_to_xiaohe("nve") == "nt"
    # Unicode ü and u: and lue/nue aliases
    assert pinyin_to_xiaohe("lü") == "lv"
    assert pinyin_to_xiaohe("nü") == "nv"
    assert pinyin_to_xiaohe("lüe") == "lt"
    assert pinyin_to_xiaohe("nüe") == "nt"
    assert pinyin_to_xiaohe("lu:") == "lv"
    assert pinyin_to_xiaohe("lu:e") == "lt"
    assert pinyin_to_xiaohe("lue") == "lt"
    assert pinyin_to_xiaohe("nue") == "nt"

    assert "lv" in xiaohe_to_pinyins("lv")
    assert "nv" in xiaohe_to_pinyins("nv")
    assert "lve" in xiaohe_to_pinyins("lt")
    assert "nve" in xiaohe_to_pinyins("nt")


def test_jqxy_u_rules() -> None:
    cases = {
        "ju": "ju", "qu": "qu", "xu": "xu", "yu": "yu",
        "jue": "jt", "que": "qt", "xue": "xt", "yue": "yt",
        "juan": "jr", "quan": "qr", "xuan": "xr", "yuan": "yr",
        "jun": "jy", "qun": "qy", "xun": "xy", "yun": "yy",
    }
    for py, code in cases.items():
        assert pinyin_to_xiaohe(py) == code
        assert py in xiaohe_to_pinyins(code)


def test_zh_ch_sh_and_all_finals() -> None:
    cases = {
        "zhi": "vi", "chi": "ii", "shi": "ui",
        "zhao": "vc", "chao": "ic", "shao": "uc",
        "zheng": "vg", "cheng": "ig", "sheng": "ug",
        "zhong": "vs", "chong": "is", "shuang": "ul",
        "zhuai": "vk", "chuai": "ik", "shuai": "uk",
        "zhui": "vv", "chui": "iv", "shui": "uv",
        "diu": "dq", "wei": "ww", "guan": "gr",
        "kun": "ky", "tie": "tp", "xiong": "xs",
        "bai": "bd", "men": "mf", "fan": "fj",
        "ling": "lk", "liang": "ll", "zou": "zz",
        "jia": "jx", "hua": "hx", "pin": "pb",
        "piao": "pn", "bian": "bm", "guo": "go",
    }
    for py, code in cases.items():
        assert pinyin_to_xiaohe(py) == code
        assert py in xiaohe_to_pinyins(code)


def test_every_valid_pinyin_roundtrips() -> None:
    for py in VALID_PINYINS:
        code = pinyin_to_xiaohe(py)
        assert len(code) == 2
        assert is_valid_xiaohe(code)
        assert py in xiaohe_to_pinyins(code)


def test_invalid_syllables_and_validation() -> None:
    assert not is_valid_xiaohe("fi")
    assert not is_valid_xiaohe("vq")
    assert not is_valid_xiaohe("bq")
    assert xiaohe_to_pinyins("fi") == []
    assert xiaohe_to_pinyins("biu") == []

    # Legal syllable table must block bogus Mandarin combinations
    assert "biu" not in xiaohe_to_pinyins("bq")
    assert "bong" not in xiaohe_to_pinyins("bs")
    assert "fi" not in xiaohe_to_pinyins("fi")

    with pytest.raises(ValueError):
        pinyin_to_xiaohe("biu")


def test_segment_xiaohe() -> None:
    assert segment_xiaohe("") == []
    assert segment_xiaohe("MWYZOO") == ["mw", "yz", "oo"]
    assert segment_xiaohe("mwyzoohvbuqi", strict=True) == ["mw", "yz", "oo", "hv", "bu", "qi"]

    with pytest.raises(ValueError):
        segment_xiaohe("mwy")  # odd length
    with pytest.raises(ValueError):
        segment_xiaohe("mw12")  # non-alpha
    with pytest.raises(ValueError):
        segment_xiaohe("mwfi", strict=True)  # invalid syllable


def test_adjacent_key_variants() -> None:
    variants = get_adjacent_key_variants("mw")
    assert variants[0] == ("mw", 0.0)
    codes = {c for c, _ in variants}
    # 'm' neighbor 'n' -> 'nw' (nei); 'w' neighbor 'e' -> 'me'
    assert "nw" in codes
    assert "me" in codes
    for c, score in variants[1:]:
        assert is_valid_xiaohe(c)
        assert score < 0.0

    # Typo on invalid syllable 'fi': QWERTY neighbors include 'fu', 'fo', 'di', 'ri', 'ti', 'ci', 'vi'
    typo_variants = get_adjacent_key_variants("fi")
    typo_codes = {c for c, _ in typo_variants}
    assert "fi" not in typo_codes
    assert {"fu", "fo", "di", "ti", "vi"}.issubset(typo_codes)


def test_taiwan_phrase_and_char_overrides() -> None:
    phrase_cases = [
        ("垃圾", ["le", "se"]),
        ("角色", ["jn", "se"]),
        ("蝸牛", ["gx", "nq"]),
        ("曝光", ["pu", "gl"]),
        ("星期", ["xk", "qi"]),
        ("品質", ["pb", "vi"]),
        ("什麼", ["uf", "me"]),
        ("因為", ["yb", "ww"]),
        ("頭髮", ["tz", "fa"]),
        ("企鵝", ["qi", "ee"]),
        ("綜合", ["zs", "he"]),
        ("接觸", ["jp", "iu"]),
        ("液體", ["ye", "ti"]),
        ("而且", ["er", "qp"]),
        ("研究", ["yj", "jq"]),
        ("應該", ["yk", "gd"]),
        ("所以", ["so", "yi"]),
        ("哦喔嗯", ["oo", "oo", "en"]),
        ("誰知道", ["uw", "vi", "dc"]),
    ]
    for text, expected_codes in phrase_cases:
        chars, codes = text_to_xiaohe(text)
        assert chars == list(text)
        assert codes == expected_codes


def test_text_to_xiaohe_skips_punctuation() -> None:
    chars, codes = text_to_xiaohe("沒有哦，會補齊！")
    assert chars == ["沒", "有", "哦", "會", "補", "齊"]
    assert codes == ["mw", "yz", "oo", "hv", "bu", "qi"]


def test_reverse_xiaohe_char_index_polyphones_and_variants() -> None:
    vocab = "和垃圾誰這哪哦喔嗯長樂"
    index = build_xiaohe_char_index(vocab)

    # 和: both Taiwan colloquial han (hj) and standard he (he) + huo
    assert "和" in index["hj"]
    assert "和" in index["he"]
    assert "和" in index["ho"]

    # 垃圾: both Taiwan le se and Mainland la ji
    assert "垃" in index["le"]
    assert "垃" in index["la"]
    assert "圾" in index["se"]
    assert "圾" in index["ji"]

    # 誰: both shei (uw) and shui (uv)
    assert "誰" in index["uw"]
    assert "誰" in index["uv"]

    # 這: both zhe (ve) and zhei (vw)
    assert "這" in index["ve"]
    assert "這" in index["vw"]

    # 哪: both na (na) and nei (nw)
    assert "哪" in index["na"]
    assert "哪" in index["nw"]

    # 喔: both o (oo) and wo (wo)
    assert "喔" in index["oo"]
    assert "喔" in index["wo"]

    # 嗯: en
    assert "嗯" in index["en"]

    # Polyphones 長 (chang/zhang) and 樂 (le/yue)
    assert "長" in index["ih"]
    assert "長" in index["vh"]
    assert "樂" in index["le"]
    assert "樂" in index["yt"]

    assert "he" in get_char_xiaohe_codes("和")
    assert "hj" in get_char_xiaohe_codes("和")


def test_yai_interjections_and_updated_taiwan_overrides() -> None:
    assert pinyin_to_xiaohe("yai") == "yd"
    assert "yai" in xiaohe_to_pinyins("yd")
    assert pinyin_to_xiaohe("hm") == "hg"
    assert pinyin_to_xiaohe("hng") == "hg"
    assert pinyin_to_xiaohe("ng") == "en"
    assert pinyin_to_xiaohe("m") == "mu"

    assert text_to_xiaohe("懸崖") == (["懸", "崖"], ["xr", "ya"])
    assert text_to_xiaohe("山崖") == (["山", "崖"], ["uj", "ya"])
    assert text_to_xiaohe("呆板") == (["呆", "板"], ["dd", "bj"])
    assert text_to_xiaohe("哼") == (["哼"], ["hg"])

    index = build_xiaohe_char_index("崖呆哼")
    assert "崖" in index["ya"]
    assert "崖" in index["yd"]
    assert "呆" in index["dd"]
    assert "呆" in index["ai"]
    assert "哼" in index["hg"]
