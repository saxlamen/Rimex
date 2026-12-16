"""Taiwan-aware pronunciation lexicon and Xiaohe Shuangpin alignment utilities."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Iterable

from opencc import OpenCC
from pypinyin import Style, pinyin as pypinyin_pinyin

from rimex.shuangpin import is_valid_xiaohe, normalize_pinyin, pinyin_to_xiaohe

_T2S = OpenCC("t2s")

# Contiguous CJK Unified Ideographs (+ Compatibility Ideographs).
_HAN_SPAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")
_HAN_CHAR_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]$")

# Phrase-level Taiwan Mandarin (國語) pronunciation overrides.
# Applied via greedy longest-match over Han spans after pypinyin phrase disambiguation.
TAIWAN_PHRASE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "垃圾": ("le", "se"),
    "垃圾車": ("le", "se", "che"),
    "垃圾桶": ("le", "se", "tong"),
    "垃圾袋": ("le", "se", "dai"),
    "角色": ("jiao", "se"),
    "主角": ("zhu", "jiao"),
    "配角": ("pei", "jiao"),
    "蝸牛": ("gua", "niu"),
    "曝光": ("pu", "guang"),
    "呆板": ("dai", "ban"),
    "懸崖": ("xuan", "ya"),
    "山崖": ("shan", "ya"),
    "蛤蜊": ("ge", "li"),
    "流血": ("liu", "xie"),
    "流血了": ("liu", "xie", "le"),
    "止血": ("zhi", "xie"),
    "貧血": ("pin", "xue"),
    "血液": ("xue", "ye"),
    "說服": ("shuo", "fu"),
    "高麗菜": ("gao", "li", "cai"),
    "牛仔褲": ("niu", "zai", "ku"),
    "滑稽": ("hua", "ji"),
    "便宜": ("pian", "yi"),
    "下載": ("xia", "zai"),
    "從容": ("cong", "rong"),
    "包庇": ("bao", "bi"),
    "分泌": ("fen", "mi"),
    "機械": ("ji", "xie"),
    "逮捕": ("dai", "bu"),
    "微軟": ("wei", "ruan"),
    "微笑": ("wei", "xiao"),
    "因為": ("yin", "wei"),
    "星期": ("xing", "qi"),
    "頭髮": ("tou", "fa"),
    "品質": ("pin", "zhi"),
    "企鵝": ("qi", "e"),
    "綜合": ("zong", "he"),
    "接觸": ("jie", "chu"),
    "液體": ("ye", "ti"),
    "而且": ("er", "qie"),
    "研究": ("yan", "jiu"),
    "應該": ("ying", "gai"),
    "所以": ("suo", "yi"),
    "什麼": ("shen", "me"),
    "甚麼": ("shen", "me"),
    "沒什麼": ("mei", "shen", "me"),
    "為什麼": ("wei", "shen", "me"),
    "幹嘛": ("gan", "ma"),
    "誰知道": ("shei", "zhi", "dao"),
    "是誰": ("shi", "shei"),
    "誰的": ("shei", "de"),
    "誰呀": ("shei", "ya"),
    "誰啊": ("shei", "a"),
    "很長": ("hen", "chang"),
    "看著": ("kan", "zhe"),
    "想著": ("xiang", "zhe"),
    "拿著": ("na", "zhe"),
    "笑著": ("xiao", "zhe"),
    "站著": ("zhan", "zhe"),
    "坐著": ("zuo", "zhe"),
    "等著": ("deng", "zhe"),
    "聽著": ("ting", "zhe"),
    "說著": ("shuo", "zhe"),
    "走著": ("zou", "zhe"),
    "跟著": ("gen", "zhe"),
    "著急": ("zhao", "ji"),
    "著火": ("zhao", "huo"),
    "睡著": ("shui", "zhao"),
    "大姊": ("da", "jie"),
    "姊姊": ("jie", "jie"),
    "姊妹": ("jie", "mei"),
    "學姊": ("xue", "jie"),
    "括號": ("gua", "hao"),
    "發酵": ("fa", "xiao"),
    "酵素": ("xiao", "su"),
    "步驟": ("bu", "zou"),
    "骰子": ("shai", "zi"),
    "堤防": ("ti", "fang"),
    "攜帶": ("xi", "dai"),
}

# Single-character primary Taiwan overrides when not covered by a longer phrase.
# Kept conservative for true context-dependent polyphones (了/得/地/還/長/樂/行/都).
TAIWAN_CHAR_OVERRIDES: dict[str, str] = {
    "哦": "o",
    "喔": "o",
    "欸": "ei",
    "嗯": "en",
    "誰": "shei",
    "這": "zhe",
    "哪": "na",
    "那": "na",
    "蛤": "ha",
    "齁": "hou",
    "吼": "hou",
    "咧": "lie",
    "囉": "luo",
    "嗎": "ma",
    "嘛": "ma",
    "呢": "ne",
    "吧": "ba",
    "啦": "la",
    "呀": "ya",
    "耶": "ye",
    "啥": "sha",
    "姊": "jie",
}

# Additional valid pinyins per character for reverse lookup (xiaohe -> candidate chars).
# Ensures both Taiwan colloquial/standard readings AND Mainland/common variants are
# accepted so user typing habits are never blocked during constrained decoding.
TAIWAN_CHAR_EXTRA_PINYINS: dict[str, tuple[str, ...]] = {
    "和": ("he", "han", "huo", "hu"),
    "垃": ("le", "la"),
    "圾": ("se", "ji"),
    "角": ("jiao", "jue"),
    "誰": ("shei", "shui"),
    "這": ("zhe", "zhei"),
    "那": ("na", "nei"),
    "哪": ("na", "nei", "ne"),
    "哦": ("o", "e"),
    "喔": ("o", "wo"),
    "欸": ("ei", "ai"),
    "誒": ("ei",),
    "嗯": ("en",),
    "蝸": ("gua", "wo"),
    "曝": ("pu", "bao"),
    "呆": ("ai", "dai"),
    "崖": ("yai", "ya"),
    "血": ("xie", "xue"),
    "削": ("xiao", "xue"),
    "波": ("bo", "po"),
    "微": ("wei",),
    "企": ("qi",),
    "綜": ("zong",),
    "觸": ("chu",),
    "液": ("ye",),
    "髮": ("fa",),
    "質": ("zhi",),
    "載": ("zai",),
    "說": ("shuo", "shui"),
    "蛤": ("ha", "ge"),
    "齁": ("hou",),
    "吼": ("hou",),
    "咧": ("lie",),
    "囉": ("luo",),
    "啥": ("sha",),
    "咱": ("zan", "za"),
    "麼": ("me", "mo"),
    "什": ("shen", "shi"),
    "沒": ("mei", "mo"),
    "嗎": ("ma",),
    "嘛": ("ma",),
    "呢": ("ne", "ni"),
    "吧": ("ba",),
    "啦": ("la",),
    "呀": ("ya",),
    "耶": ("ye",),
    "長": ("chang", "zhang"),
    "樂": ("le", "yue"),
    "還": ("hai", "huan"),
    "行": ("xing", "hang"),
    "重": ("zhong", "chong"),
    "覺": ("jue", "jiao"),
    "得": ("de", "dei"),
    "了": ("le", "liao"),
    "都": ("dou", "du"),
    "著": ("zhe", "zhao", "zhuo", "zhu"),
    "差": ("cha", "chai"),
    "乾": ("gan", "qian"),
    "調": ("diao", "tiao"),
    "傳": ("chuan", "zhuan"),
    "彈": ("tan", "dan"),
    "便": ("bian", "pian"),
    "省": ("sheng", "xing"),
    "率": ("lv", "shuai"),
    "給": ("gei", "ji"),
    "落": ("luo", "la", "lao"),
    "露": ("lu", "lou"),
    "模": ("mo", "mu"),
    "解": ("jie", "xie"),
    "參": ("can", "shen"),
    "曾": ("ceng", "zeng"),
    "藏": ("cang", "zang"),
    "盛": ("sheng", "cheng"),
    "稱": ("cheng", "chen"),
    "降": ("jiang", "xiang"),
    "強": ("qiang", "jiang"),
    "單": ("dan", "shan"),
    "卡": ("ka", "qia"),
    "咖": ("ka", "ga"),
    "嚇": ("xia", "he"),
    "泊": ("bo", "po"),
    "奇": ("qi", "ji"),
    "宿": ("su", "xiu"),
    "薄": ("bao", "bo"),
    "剝": ("bo", "bao"),
    "塞": ("sai", "se"),
    "朝": ("chao", "zhao"),
    "數": ("shu",),
    "處": ("chu",),
    "轉": ("zhuan",),
    "教": ("jiao",),
    "空": ("kong",),
    "好": ("hao",),
    "為": ("wei",),
    "假": ("jia",),
    "難": ("nan",),
    "倒": ("dao",),
    "看": ("kan",),
    "少": ("shao",),
    "中": ("zhong",),
    "間": ("jian",),
    "相": ("xiang",),
    "應": ("ying",),
    "分": ("fen",),
    "正": ("zheng",),
    "背": ("bei",),
    "供": ("gong",),
    "擔": ("dan",),
    "量": ("liang",),
    "種": ("zhong",),
    "禁": ("jin",),
    "將": ("jiang",),
    "占": ("zhan",),
    "只": ("zhi",),
    "切": ("qie",),
    "發": ("fa",),
    "姊": ("jie", "zi"),
    "熟": ("shu", "shou"),
    "括": ("kuo", "gua"),
    "酵": ("jiao", "xiao"),
    "堤": ("di", "ti"),
    "驟": ("zhou", "zou"),
    "骰": ("tou", "shai"),
    "攜": ("xie", "xi"),
    "艘": ("sou", "sao"),
    "棲": ("qi", "xi"),
    "拎": ("lin", "ling"),
    "幢": ("chuang", "zhuang"),
    "莘": ("shen", "xin"),
    "的": ("de", "di"),
    "地": ("di", "de"),
    "色": ("se", "shai"),
    "弄": ("nong", "long"),
    "凹": ("ao", "wa"),
    "雀": ("que", "qiao"),
    "核": ("he", "hu"),
    "秘": ("mi", "bi"),
    "尋": ("xun", "xin"),
}

_MAX_PHRASE_LEN = max((len(k) for k in TAIWAN_PHRASE_OVERRIDES), default=1)


def _is_han_char(ch: str) -> bool:
    return bool(_HAN_CHAR_RE.match(ch))


def _span_to_pinyins(span: str) -> list[str]:
    """Convert a contiguous Han character span to aligned Taiwan-preferred pinyins."""
    # Convert to Simplified for pypinyin phrase disambiguation, preserving char alignment.
    query_span = _T2S.convert(span)
    if len(query_span) != len(span):
        query_span = span
    raw = pypinyin_pinyin(query_span, style=Style.NORMAL, heteronym=False, errors="default")
    pinyins: list[str] = [item[0] for item in raw]

    # Apply conservative single-character Taiwan overrides.
    for idx, ch in enumerate(span):
        if ch in TAIWAN_CHAR_OVERRIDES:
            pinyins[idx] = TAIWAN_CHAR_OVERRIDES[ch]

    # Apply greedy longest-match phrase overrides.
    n = len(span)
    i = 0
    while i < n:
        matched_len = 0
        max_len = min(_MAX_PHRASE_LEN, n - i)
        for length in range(max_len, 1, -1):
            sub = span[i : i + length]
            if sub in TAIWAN_PHRASE_OVERRIDES:
                pinyins[i : i + length] = list(TAIWAN_PHRASE_OVERRIDES[sub])
                matched_len = length
                break
        if matched_len > 0:
            i += matched_len
        else:
            i += 1

    return [normalize_pinyin(py) for py in pinyins]


def text_to_xiaohe(text: str, skip_unknown: bool = False) -> tuple[list[str], list[str]]:
    """Convert Traditional Chinese text into aligned ``(chars, xiaohe_codes)``.

    Non-Han characters (spaces, punctuation, digits, Latin letters) are skipped so
    only Han characters and their 2-letter Xiaohe codes are returned.

    Args:
        text: Input Traditional Chinese sentence.
        skip_unknown: If True, skip any Han character whose reading cannot be
            mapped to a valid Xiaohe syllable instead of raising ``ValueError``.
    """
    chars: list[str] = []
    codes: list[str] = []

    for match in _HAN_SPAN_RE.finditer(text):
        span = match.group(0)
        pinyins = _span_to_pinyins(span)
        for ch, py in zip(span, pinyins):
            try:
                code = pinyin_to_xiaohe(py)
            except ValueError:
                if skip_unknown:
                    continue
                raise
            chars.append(ch)
            codes.append(code)

    return chars, codes


def get_char_xiaohe_codes(ch: str) -> list[str]:
    """Return all valid Xiaohe codes for a single Han character (including polyphones)."""
    if not _is_han_char(ch):
        return []

    candidate_pinyins: list[str] = []
    if ch in TAIWAN_CHAR_OVERRIDES:
        candidate_pinyins.append(TAIWAN_CHAR_OVERRIDES[ch])
    if ch in TAIWAN_CHAR_EXTRA_PINYINS:
        candidate_pinyins.extend(TAIWAN_CHAR_EXTRA_PINYINS[ch])

    raw = pypinyin_pinyin(ch, style=Style.NORMAL, heteronym=True, errors="ignore")
    if raw:
        candidate_pinyins.extend(raw[0])

    seen_codes: list[str] = []
    seen_set: set[str] = set()
    for py in candidate_pinyins:
        try:
            code = pinyin_to_xiaohe(py)
        except ValueError:
            continue
        if is_valid_xiaohe(code) and code not in seen_set:
            seen_set.add(code)
            seen_codes.append(code)

    return seen_codes


def build_xiaohe_char_index(vocab_chars: Iterable[str]) -> dict[str, list[str]]:
    """Map every 2-letter Xiaohe code to all valid candidate characters in ``vocab_chars``.

    Includes polyphones and both Taiwan-preferred and common pronunciation variants
    so user typing habits are never blocked during constrained decoding.
    """
    index: dict[str, list[str]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()

    for ch in vocab_chars:
        if not _is_han_char(ch):
            continue
        for code in get_char_xiaohe_codes(ch):
            pair = (code, ch)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                index[code].append(ch)

    return dict(index)


def _get_primary_char_xiaohe(ch: str) -> list[str]:
    """Return primary modern Xiaohe code(s) + explicit Taiwan variants for a Han char."""
    if not _is_han_char(ch):
        return []

    pinyins: list[str] = []
    if ch in TAIWAN_CHAR_OVERRIDES:
        pinyins.append(TAIWAN_CHAR_OVERRIDES[ch])
    else:
        raw = pypinyin_pinyin(ch, style=Style.NORMAL, heteronym=False, errors="ignore")
        if raw and raw[0]:
            pinyins.append(raw[0][0])

    if ch in TAIWAN_CHAR_EXTRA_PINYINS:
        pinyins.extend(TAIWAN_CHAR_EXTRA_PINYINS[ch])

    codes: list[str] = []
    seen: set[str] = set()
    for py in pinyins:
        try:
            code = pinyin_to_xiaohe(py)
        except ValueError:
            continue
        if is_valid_xiaohe(code) and code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


# Equal-preferred Xiaohe codes where Taiwan speakers split naturally across variants
# (so neither variant receives a corpus-absence log-prior penalty).
TAIWAN_EQUAL_PREFERRED_CODES: dict[str, tuple[str, ...]] = {
    "和": ("he", "hj"),
    "誰": ("uw", "uv"),
    "這": ("ve", "vw"),
    "那": ("na", "nw"),
    "哪": ("na", "nw"),
    "垃": ("le", "la"),
    "圾": ("se", "ji"),
    "角": ("jn", "jt"),
    "崖": ("ya", "yd"),
    "呆": ("dd", "ai"),
    "血": ("xp", "xt"),
    "喔": ("oo", "wo"),
    "欸": ("ei", "ai"),
    "姊": ("jp",),
    "熟": ("uu", "uz"),
    "括": ("ko", "gx"),
    "酵": ("jn", "xn"),
    "堤": ("di", "ti"),
    "驟": ("vz", "zz"),
    "骰": ("tz", "ud"),
    "攜": ("xp", "xi"),
    "艘": ("sz", "sc"),
    "棲": ("qi", "xi"),
    "拎": ("lb", "lk"),
    "幢": ("il", "vl"),
    "莘": ("uf", "xb"),
}

# Explicit soft log-prior penalties for valid secondary readings so high-frequency
# characters never hijack ordinary homophones (e.g., 姊/zi never hijacks 打字).
TAIWAN_SECONDARY_PRIOR_OVERRIDES: dict[tuple[str, str], float] = {
    ("姊", "zi"): -4.0,
    ("的", "di"): -3.0,
    ("地", "de"): -2.5,
    ("色", "ud"): -2.5,
    ("弄", "ls"): -2.0,
    ("凹", "wa"): -1.5,
    ("落", "lc"): -2.5,
    ("雀", "qn"): -2.0,
    ("核", "hu"): -2.5,
    ("秘", "bi"): -3.0,
    ("尋", "xb"): -2.5,
}


def build_calibrated_xiaohe_index_and_priors(
    vocab_chars: Iterable[str],
    corpus_lines: Iterable[str],
    min_ratio: float = 0.01,
    min_count: int = 5,
    max_lines: int = 500_000,
    min_prob_floor: float = 0.005,
) -> tuple[dict[str, list[str]], dict[str, dict[str, float]]]:
    """Build a corpus-calibrated Xiaohe -> Han char index AND per-(code, char) log-priors.

    Returns ``(char_index, char_priors)`` where ``char_priors[code][ch]`` is the
    normalized log-prior penalty ``<= 0.0`` (``0.0`` for the character's top reading
    and for ``TAIWAN_EQUAL_PREFERRED_CODES``).
    """
    pair_counts: Counter[tuple[str, str]] = Counter()
    char_totals: Counter[str] = Counter()

    for idx, line in enumerate(corpus_lines):
        if idx >= max_lines:
            break
        chars, codes = text_to_xiaohe(line, skip_unknown=True)
        for ch, code in zip(chars, codes):
            pair_counts[(ch, code)] += 1
            char_totals[ch] += 1

    # Group empirical codes by character for O(1) lookup.
    empirical_codes: dict[str, list[str]] = defaultdict(list)
    for (ch, code), cnt in pair_counts.items():
        if cnt >= min_count:
            total = char_totals[ch]
            if total > 0 and (cnt / total) >= min_ratio:
                empirical_codes[ch].append(code)

    index: dict[str, list[str]] = defaultdict(list)
    priors: dict[str, dict[str, float]] = defaultdict(dict)
    seen_pairs: set[tuple[str, str]] = set()

    for ch in vocab_chars:
        if not _is_han_char(ch):
            continue
        primary_codes = _get_primary_char_xiaohe(ch)
        allowed: list[str] = []
        seen_c: set[str] = set()
        for code in primary_codes + empirical_codes.get(ch, []):
            if code not in seen_c:
                seen_c.add(code)
                allowed.append(code)
        if not allowed:
            continue

        total = char_totals[ch]
        equal_set = set(TAIWAN_EQUAL_PREFERRED_CODES.get(ch, ()))

        if total > 0:
            raw_logs = {
                code: math.log(max(pair_counts[(ch, code)] / total, min_prob_floor))
                for code in allowed
            }
            max_raw = max(raw_logs.values())
            char_code_priors = {
                code: (
                    TAIWAN_SECONDARY_PRIOR_OVERRIDES[(ch, code)]
                    if (ch, code) in TAIWAN_SECONDARY_PRIOR_OVERRIDES
                    else (0.0 if code in equal_set else round(raw_logs[code] - max_raw, 4))
                )
                for code in allowed
            }
        else:
            char_code_priors = {
                code: (
                    TAIWAN_SECONDARY_PRIOR_OVERRIDES[(ch, code)]
                    if (ch, code) in TAIWAN_SECONDARY_PRIOR_OVERRIDES
                    else (0.0 if (i == 0 or code in equal_set) else -2.0)
                )
                for i, code in enumerate(allowed)
            }

        for code in allowed:
            pair = (code, ch)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                index[code].append(ch)
            priors[code][ch] = char_code_priors[code]

    return dict(index), dict(priors)


def build_calibrated_xiaohe_index(
    vocab_chars: Iterable[str],
    corpus_lines: Iterable[str],
    min_ratio: float = 0.01,
    min_count: int = 5,
    max_lines: int = 250_000,
) -> dict[str, list[str]]:
    """Build a corpus-calibrated Xiaohe -> Han char index free of archaic ghost heteronyms."""
    index, _ = build_calibrated_xiaohe_index_and_priors(
        vocab_chars=vocab_chars,
        corpus_lines=corpus_lines,
        min_ratio=min_ratio,
        min_count=min_count,
        max_lines=max_lines,
    )
    return index
