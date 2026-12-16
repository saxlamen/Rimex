"""Standard Xiaohe Shuangpin (小鶴雙拼) bidirectional syllable engine."""

from __future__ import annotations

from collections import defaultdict

# Initial (聲母) -> Xiaohe key. Unlisted standard initials map to themselves.
INITIAL_TO_KEY: dict[str, str] = {
    "sh": "u",
    "ch": "i",
    "zh": "v",
}

# Final (韻母) -> Xiaohe key.
# Note: after l/n, ü is represented as 'v' (lv -> lv, nv -> nv, lve -> lt, nve -> nt).
# After j/q/x/y, ü is spelled 'u' in standard pinyin (ju, jue, juan, jun).
FINAL_TO_KEY: dict[str, str] = {
    "iu": "q",
    "ei": "w",
    "e": "e",
    "uan": "r",
    "ue": "t",
    "ve": "t",
    "un": "y",
    "u": "u",
    "i": "i",
    "uo": "o",
    "o": "o",
    "ie": "p",
    "a": "a",
    "ong": "s",
    "iong": "s",
    "ai": "d",
    "en": "f",
    "eng": "g",
    "ang": "h",
    "an": "j",
    "uai": "k",
    "ing": "k",
    "uang": "l",
    "iang": "l",
    "ou": "z",
    "ia": "x",
    "ua": "x",
    "ao": "c",
    "ui": "v",
    "v": "v",
    "in": "b",
    "iao": "n",
    "ian": "m",
}

# Zero-initial (零聲母) Xiaohe rules:
# - 1-letter final (a, o, e): doubled (aa, oo, ee)
# - 2-letter final (ai, ei, ao, ou, an, en, er): as-is
# - 3-letter final (ang, eng): first letter + Xiaohe final key (ah, eg)
ZERO_INITIAL_MAP: dict[str, str] = {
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

# Complete table of legal Mandarin syllables (canonical ASCII pinyin, 'v' for ü after l/n).
VALID_PINYINS: tuple[str, ...] = (
    # Zero-initial
    "a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
    # b
    "ba", "bo", "bai", "bei", "bao", "ban", "ben", "bang", "beng",
    "bi", "bie", "biao", "bian", "bin", "bing", "bu",
    # p
    "pa", "po", "pai", "pei", "pao", "pou", "pan", "pen", "pang", "peng",
    "pi", "pie", "piao", "pian", "pin", "ping", "pu",
    # m
    "ma", "mo", "me", "mai", "mei", "mao", "mou", "man", "men", "mang", "meng",
    "mi", "mie", "miao", "miu", "mian", "min", "ming", "mu",
    # f
    "fa", "fo", "fei", "fou", "fan", "fen", "fang", "feng", "fu",
    # d
    "da", "de", "dai", "dei", "dao", "dou", "dan", "den", "dang", "deng", "dong",
    "di", "dia", "die", "diao", "diu", "dian", "ding",
    "du", "duo", "dui", "duan", "dun",
    # t
    "ta", "te", "tai", "tei", "tao", "tou", "tan", "tang", "teng", "tong",
    "ti", "tie", "tiao", "tian", "ting",
    "tu", "tuo", "tui", "tuan", "tun",
    # n
    "na", "ne", "nai", "nei", "nao", "nou", "nan", "nen", "nang", "neng", "nong",
    "ni", "nie", "niao", "niu", "nian", "nin", "niang", "ning",
    "nu", "nuo", "nuan", "nv", "nve",
    # l
    "la", "lo", "le", "lai", "lei", "lao", "lou", "lan", "lang", "leng", "long",
    "li", "lia", "lie", "liao", "liu", "lian", "lin", "liang", "ling",
    "lu", "luo", "luan", "lun", "lv", "lve",
    # g
    "ga", "ge", "gai", "gei", "gao", "gou", "gan", "gen", "gang", "geng", "gong",
    "gu", "gua", "guo", "guai", "gui", "guan", "gun", "guang",
    # k
    "ka", "ke", "kai", "kei", "kao", "kou", "kan", "ken", "kang", "keng", "kong",
    "ku", "kua", "kuo", "kuai", "kui", "kuan", "kun", "kuang",
    # h
    "ha", "he", "hai", "hei", "hao", "hou", "han", "hen", "hang", "heng", "hong",
    "hu", "hua", "huo", "huai", "hui", "huan", "hun", "huang",
    # j
    "ji", "jia", "jie", "jiao", "jiu", "jian", "jin", "jiang", "jing", "jiong",
    "ju", "jue", "juan", "jun",
    # q
    "qi", "qia", "qie", "qiao", "qiu", "qian", "qin", "qiang", "qing", "qiong",
    "qu", "que", "quan", "qun",
    # x
    "xi", "xia", "xie", "xiao", "xiu", "xian", "xin", "xiang", "xing", "xiong",
    "xu", "xue", "xuan", "xun",
    # zh
    "zha", "zhe", "zhi", "zhai", "zhei", "zhao", "zhou", "zhan", "zhen", "zhang", "zheng", "zhong",
    "zhu", "zhua", "zhuo", "zhuai", "zhui", "zhuan", "zhun", "zhuang",
    # ch
    "cha", "che", "chi", "chai", "chao", "chou", "chan", "chen", "chang", "cheng", "chong",
    "chu", "chua", "chuo", "chuai", "chui", "chuan", "chun", "chuang",
    # sh
    "sha", "she", "shi", "shai", "shei", "shao", "shou", "shan", "shen", "shang", "sheng",
    "shu", "shua", "shuo", "shuai", "shui", "shuan", "shun", "shuang",
    # r
    "re", "ri", "rao", "rou", "ran", "ren", "rang", "reng", "rong",
    "ru", "rua", "ruo", "rui", "ruan", "run",
    # z
    "za", "ze", "zi", "zai", "zei", "zao", "zou", "zan", "zen", "zang", "zeng", "zong",
    "zu", "zuo", "zui", "zuan", "zun",
    # c
    "ca", "ce", "ci", "cai", "cao", "cou", "can", "cen", "cang", "ceng", "cong",
    "cu", "cuo", "cui", "cuan", "cun",
    # s
    "sa", "se", "si", "sai", "sao", "sou", "san", "sen", "sang", "seng", "song",
    "su", "suo", "sui", "suan", "sun",
    # y
    "ya", "yai", "yo", "ye", "yi", "yao", "you", "yan", "yin", "yang", "ying", "yong",
    "yu", "yue", "yuan", "yun",
    # w
    "wa", "wo", "wu", "wai", "wei", "wan", "wen", "wang", "weng",
)

VALID_PINYIN_SET: frozenset[str] = frozenset(VALID_PINYINS)

# QWERTY physical key adjacency: (horizontal neighbors, diagonal/vertical neighbors).
_QWERTY_SAME_ROW_ADJ: dict[str, str] = {
    "q": "w", "w": "qe", "e": "wr", "r": "et", "t": "ry", "y": "tu", "u": "yi", "i": "uo", "o": "ip", "p": "o",
    "a": "s", "s": "ad", "d": "sf", "f": "dg", "g": "fh", "h": "gj", "j": "hk", "k": "jl", "l": "k",
    "z": "x", "x": "zc", "c": "xv", "v": "cb", "b": "vn", "n": "bm", "m": "n",
}

_QWERTY_CROSS_ROW_ADJ: dict[str, str] = {
    "q": "as", "w": "as", "e": "sd", "r": "df", "t": "fg", "y": "gh", "u": "hj", "i": "jk", "o": "kl", "p": "l",
    "a": "qwz", "s": "qwezx", "d": "werxc", "f": "ertcv", "g": "rtyvb", "h": "tyubn", "j": "yuinm", "k": "uiom", "l": "iop",
    "z": "as", "x": "sd", "c": "df", "v": "fg", "b": "gh", "n": "hj", "m": "jk",
}

SAME_ROW_TYPO_PENALTY = -2.5
CROSS_ROW_TYPO_PENALTY = -3.5


_INTERJECTION_PINYIN_MAP: dict[str, str] = {
    "hm": "heng",
    "hng": "heng",
    "ng": "en",
    "n": "en",
    "m": "mu",
}


def normalize_pinyin(pinyin: str) -> str:
    """Normalize a raw pinyin string to canonical ASCII lowercase without tone digits."""
    p = pinyin.strip().lower()
    if p and p[-1].isdigit():
        p = p[:-1]
    if p in _INTERJECTION_PINYIN_MAP:
        return _INTERJECTION_PINYIN_MAP[p]
    p = p.replace("u:", "v").replace("ü", "v")
    if len(p) >= 2 and p[0] in ("j", "q", "x", "y") and p[1] == "v":
        p = p[0] + "u" + p[2:]
    if p in ("lue", "nue"):
        p = p[0] + "ve"
    return p


def _split_pinyin(pinyin: str) -> tuple[str, str]:
    """Split a canonical pinyin syllable into (initial, final)."""
    if pinyin in ZERO_INITIAL_MAP:
        return "", pinyin
    for ini in ("zh", "ch", "sh"):
        if pinyin.startswith(ini):
            return ini, pinyin[2:]
    if pinyin and pinyin[0] in "bpmfdtnlgkhjqxrzcsyw":
        return pinyin[0], pinyin[1:]
    raise ValueError(f"Invalid Mandarin pinyin syllable: {pinyin!r}")


def pinyin_to_xiaohe(pinyin: str) -> str:
    """Convert a Mandarin pinyin syllable to its 2-letter Standard Xiaohe Shuangpin code."""
    norm = normalize_pinyin(pinyin)
    if norm not in VALID_PINYIN_SET:
        raise ValueError(f"Unsupported or invalid Mandarin pinyin: {pinyin!r} (normalized: {norm!r})")

    if norm in ZERO_INITIAL_MAP:
        return ZERO_INITIAL_MAP[norm]

    initial, final = _split_pinyin(norm)
    initial_key = INITIAL_TO_KEY.get(initial, initial)
    if final not in FINAL_TO_KEY:
        raise ValueError(f"No Xiaohe mapping for final {final!r} in {pinyin!r}")
    return initial_key + FINAL_TO_KEY[final]


def _build_reverse_map() -> dict[str, list[str]]:
    reverse: dict[str, list[str]] = defaultdict(list)
    for py in VALID_PINYINS:
        code = pinyin_to_xiaohe(py)
        reverse[code].append(py)
    return {code: sorted(pys) for code, pys in reverse.items()}


_XIAOHE_TO_PINYINS: dict[str, list[str]] = _build_reverse_map()
VALID_XIAOHE_CODES: frozenset[str] = frozenset(_XIAOHE_TO_PINYINS.keys())


def xiaohe_to_pinyins(code: str) -> list[str]:
    """Return all valid full Mandarin pinyins for a 2-letter Xiaohe code."""
    return list(_XIAOHE_TO_PINYINS.get(code.strip().lower(), ()))


def is_valid_xiaohe(code: str) -> bool:
    """Return True if the 2-letter string is a valid Standard Xiaohe syllable code."""
    return code.strip().lower() in VALID_XIAOHE_CODES


def segment_xiaohe(keys: str, strict: bool = False) -> list[str]:
    """Split a continuous even-length Xiaohe keystream into 2-letter syllable codes.

    Args:
        keys: Continuous alphabetic keystream (e.g. ``'mwyzoohvbuqi'``).
        strict: If True, raise ValueError if any 2-letter chunk is not a valid Xiaohe code.
    """
    cleaned = keys.strip().lower()
    if not cleaned:
        return []
    if not cleaned.isascii() or not cleaned.isalpha():
        raise ValueError(f"Xiaohe keystream must contain only ASCII letters: {keys!r}")
    if len(cleaned) % 2 != 0:
        raise ValueError(f"Xiaohe keystream length must be even, got {len(cleaned)}: {keys!r}")

    syllables = [cleaned[i : i + 2] for i in range(0, len(cleaned), 2)]
    if strict:
        invalid = [s for s in syllables if not is_valid_xiaohe(s)]
        if invalid:
            raise ValueError(f"Invalid Xiaohe syllable(s) in {keys!r}: {invalid}")
    return syllables


def get_adjacent_key_variants(code: str) -> list[tuple[str, float]]:
    """Return valid Xiaohe codes reachable by exact match or 1-key QWERTY typo.

    Returns a list of ``(xiaohe_code, log_prob_penalty)`` tuples sorted from highest
    score (``0.0`` for exact match) to lowest. Only valid Xiaohe codes are returned.
    """
    c = code.strip().lower()
    if len(c) != 2 or not c.isascii() or not c.isalpha():
        return []

    best_scores: dict[str, float] = {}
    if is_valid_xiaohe(c):
        best_scores[c] = 0.0

    for pos in (0, 1):
        ch = c[pos]
        other = c[1 - pos]
        for neighbor_map, penalty in (
            (_QWERTY_SAME_ROW_ADJ, SAME_ROW_TYPO_PENALTY),
            (_QWERTY_CROSS_ROW_ADJ, CROSS_ROW_TYPO_PENALTY),
        ):
            for nb in neighbor_map.get(ch, ""):
                cand = (nb + other) if pos == 0 else (other + nb)
                if is_valid_xiaohe(cand):
                    if cand not in best_scores or penalty > best_scores[cand]:
                        best_scores[cand] = penalty

    return sorted(best_scores.items(), key=lambda item: (-item[1], item[0]))
