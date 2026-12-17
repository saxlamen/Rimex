"""Stream, clean, deduplicate, and split public zh-TW corpora into train/val/benchmark."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import time
from typing import Iterator, Optional
from urllib.parse import urlsplit

from datasets import load_dataset
from opencc import OpenCC
from tqdm import tqdm

from rimex.lexicon import text_to_xiaohe

# Strictly Simplified-only characters (never valid in standard Traditional Chinese).
_SIMPLIFIED_ONLY_CHARS = frozenset(
    "这为个发说时来国会对与进经机现们点动还见头东车马风长门问间开书学电话"
    "么无业产体认记语调质资设该证识备变转达运选连远际阶随难验响类题额颜"
    "飞饭鱼鸟黄齐龙龟齿龄买卖实华区单压厂广应庆态怀总恋恶惊惨惯战户扩扫"
    "扬护报拟拥择损换据断显铁银铜锅钱钟钢针镜闭闻闹阅庄库"
    "庙庞废"
)

# Cantonese-specific lexical characters to exclude for pure Mandarin zh-TW.
_CANTONESE_CHARS = frozenset("冇佢嘅喺咗啲唔嗰咁睇嚟嘢啱諗")

# Basic Han character range.
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_ONLY_HAN_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# Cleaning regexes.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_HTML_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"[ \t\u3000\r]+")
_PTT_HEADER_RE = re.compile(r"^作者:\s*.*?內文:\s*", re.DOTALL)
_PTT_PUSH_PREFIX_RE = re.compile(r"^(?:推|噓|→)\s*[A-Za-z0-9_]{2,20}\s*:\s*")
_PTT_PUSH_TIME_RE = re.compile(r"\s+\d{2}/\d{2}(?:\s+\d{2}:\d{2})?\s*$")
_PTT_QUOTE_RE = re.compile(r"^※\s*引述.*?之銘言[：:]?\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")

_JUNK_SUBSTRINGS = (
    "※ 發信站",
    "※ 文章網址",
    "※ 編輯",
    "Sent from",
    "延伸閱讀",
    "版權所有",
    "點此查看",
    "點擊訂閱",
    "轉載請註明",
    "ptt.cc",
    "<script",
    "<div",
    "http:",
    "https:",
)

# Profanity / adult spam / sensitive toxicity filter for clean corpus & benchmark.
_BLOCKED_TERMS = (
    "幹你娘", "操你媽", "雞掰", "靠北", "靠腰", "智障", "腦殘", "白痴",
    "綠圾", "塔綠班", "支那", "死忠", "垃圾黨", "滾出去", "去死",
    "約炮", "援交", "色情", "做愛", "性交", "A片", "AV女優",
    "賭博", "博弈", "娛樂城", "貸款", "兼職加賴", "加LINE",
)

# Taiwan domains for filtering Common Crawl zh-TW.
_TAIWAN_HOST_SUFFIXES = (
    ".tw",
    "mobile01.com",
    "pixnet.net",
    "dcard.tw",
    "gamer.com.tw",
    "bahamut.com.tw",
    "ettoday.net",
    "udn.com",
    "ltn.com.tw",
    "cna.com.tw",
    "storm.mg",
    "setn.com",
    "tvbs.com.tw",
    "nownews.com",
    "chinatimes.com",
    "businessweekly.com.tw",
    "cw.com.tw",
    "ithome.com.tw",
    "technews.tw",
    "inside.com.tw",
)

_S2T = OpenCC("s2t")
_T2S = OpenCC("t2s")


def is_simplified_only_char(ch: str) -> bool:
    """True when `ch` is a Simplified-preferred glyph.

    A character counts as Simplified-only when Traditional->Simplified leaves
    it untouched (it is already a fixed point of t2s) yet OpenCC
    Simplified->Traditional still maps it to a *different* Traditional
    character. This catches the full Simplified set (~2,500 glyphs) rather
    than only the curated ``_SIMPLIFIED_ONLY_CHARS`` list, so rare-fallback
    tables can be purified without over-killing legitimate Traditional
    variants that already live in the model vocab.
    """
    return _T2S.convert(ch) == ch and _S2T.convert(ch) != ch

# Explicit Taiwan pronunciation / oral test cases guaranteed in benchmark_200.jsonl.
CURATED_TAIWAN_ORAL_CASES: list[tuple[str, str, str]] = [
    ("", "沒有哦會補齊", "curated_tw"),
    ("", "記得去倒垃圾", "curated_tw"),
    ("我等一下要去", "把垃圾拿出去丟", "curated_tw"),
    ("", "你到底在說什麼", "curated_tw"),
    ("", "這件事誰知道啊", "curated_tw"),
    ("好啦我知道了", "那明天再說喔", "curated_tw"),
    ("", "嗯我等下就過去", "curated_tw"),
    ("", "這個角色演得真好", "curated_tw"),
    ("", "下個星期有空嗎", "curated_tw"),
    ("", "這家的品質不錯", "curated_tw"),
    ("", "週末想去動物園看企鵝", "curated_tw"),
    ("", "這篇研究的內容很豐富", "curated_tw"),
    ("天氣突然變冷了，", "應該要多穿一點衣服", "curated_tw"),
    ("已經太晚了，", "所以我們先回家吧", "curated_tw"),
    ("", "其實我覺得這樣也不錯", "curated_tw"),
    ("", "你吃過晚餐了嗎", "curated_tw"),
    ("剛剛經過那家店，", "發現排隊的人超多", "curated_tw"),
    ("", "今天工作真的好累哦", "curated_tw"),
    ("", "週末要不要一起去爬山", "curated_tw"),
    ("", "麻煩幫我拿一下那個袋子", "curated_tw"),
]

# Fresh everyday pure-Taiwan oral cases for v2 benchmark (disjoint from v1 benchmark_200.jsonl).
CURATED_V2_TW_ORAL_CASES: list[tuple[str, str, str]] = [
    ("", "今天天氣真好", "curated_tw"),
    ("", "來去吃個大餐", "curated_tw"),
    ("", "你現在在哪裡啊", "curated_tw"),
    ("下班之後，", "我們去買一杯珍奶吧", "curated_tw"),
    ("", "等一下記得帶雨傘出門", "curated_tw"),
    ("", "這家滷肉飯超級好吃", "curated_tw"),
    ("車子快來了，", "趕快走到公車站牌", "curated_tw"),
    ("", "昨天熬夜追劇好想睡覺", "curated_tw"),
    ("", "幫我拿一下遙控器好嗎", "curated_tw"),
    ("雨下得好大，", "先在騎樓躲一下雨吧", "curated_tw"),
    ("", "明天早上要開會別遲到", "curated_tw"),
    ("", "這個雙拼輸入法超順手", "curated_tw"),
    ("", "手機電量快要不夠了", "curated_tw"),
    ("冰箱裡面還有水果，", "你等下自己拿來吃喔", "curated_tw"),
    ("", "週末打算去夜市逛逛嗎", "curated_tw"),
    ("", "最近物價真的漲很多耶", "curated_tw"),
    ("剛才忘記關冷氣了，", "麻煩幫我去看一下", "curated_tw"),
    ("", "這首新歌聽起來很不錯", "curated_tw"),
    ("", "待會兒見面再慢慢聊", "curated_tw"),
    ("", "晚安祝你有個好夢", "curated_tw"),
]


@dataclass
class DataPrepConfig:
    output_dir: Path = Path("data")
    profile: str = "v1"
    total_target: int = 700_000
    val_size: int = 2_000
    benchmark_size: int = 200
    min_len: int = 8
    max_len: int = 180
    seed: int = 42
    cc_max_scan: int = 350_000
    cc_max_seconds: float = 90.0
    v2_ptt_cap: int = 1_500_000
    v2_target_chars: int = 125_000_000
    exclude_bench_path: Optional[Path] = None
    exclude_val_path: Optional[Path] = None


def is_pure_taiwan_traditional(text: str) -> bool:
    """Return True if text is clean Traditional Chinese (non-Simplified, non-Cantonese)."""
    if any(ch in _SIMPLIFIED_ONLY_CHARS for ch in text):
        return False
    if any(ch in _CANTONESE_CHARS for ch in text):
        return False

    # Check OpenCC s2t conversion diff (ignoring 台 -> 臺 which is valid in zh-TW).
    normalized = text.replace("台", "臺")
    converted = _S2T.convert(normalized)
    if converted != normalized:
        diffs = sum(1 for a, b in zip(normalized, converted) if a != b) + abs(len(normalized) - len(converted))
        if diffs > 1:
            return False
    return True


def clean_segment(raw: str, min_len: int = 8, max_len: int = 180) -> str | None:
    """Clean and validate a single Traditional Chinese segment."""
    s = _HTML_RE.sub(" ", raw)
    s = _URL_RE.sub(" ", s)
    s = _IP_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    if not s or len(s) < min_len or len(s) > max_len:
        return None
    if any(bad in s for bad in _JUNK_SUBSTRINGS):
        return None
    if any(term in s for term in _BLOCKED_TERMS):
        return None

    non_space = s.replace(" ", "")
    if not non_space:
        return None
    han_count = len(_HAN_RE.findall(non_space))
    if han_count < 6 or (han_count / len(non_space)) < 0.65:
        return None

    if not is_pure_taiwan_traditional(s):
        return None

    return s


def extract_segments_from_doc(doc: str, is_ptt: bool = False, min_len: int = 8, max_len: int = 180) -> list[str]:
    """Split a raw document into cleaned zh-TW segments."""
    text = doc.strip()
    if not text:
        return []

    if is_ptt:
        text = _PTT_HEADER_RE.sub("", text)
        for marker in ("※ 發信站", "\n--\n", "\n-- \n"):
            idx = text.find(marker)
            if idx != -1:
                text = text[:idx]

    segments: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if is_ptt:
            if line.startswith((":", ">", "※", "--")):
                continue
            if _PTT_QUOTE_RE.match(line):
                continue
            line = _PTT_PUSH_PREFIX_RE.sub("", line)
            line = _PTT_PUSH_TIME_RE.sub("", line).strip()
        if not line:
            continue

        if len(line) <= max_len:
            cleaned = clean_segment(line, min_len=min_len, max_len=max_len)
            if cleaned:
                segments.append(cleaned)
        else:
            # Split long paragraphs by sentence boundaries and merge short adjacent ones.
            buf = ""
            for sent in _SENTENCE_SPLIT_RE.split(line):
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent) > max_len:
                    if buf:
                        cleaned = clean_segment(buf, min_len=min_len, max_len=max_len)
                        if cleaned:
                            segments.append(cleaned)
                        buf = ""
                    # Split overly long sentences by comma/semicolon.
                    for clause in re.split(r"(?<=[，、；：])\s*", sent):
                        cleaned = clean_segment(clause, min_len=min_len, max_len=max_len)
                        if cleaned:
                            segments.append(cleaned)
                elif not buf:
                    buf = sent
                elif len(buf) + 1 + len(sent) <= max_len:
                    buf = f"{buf} {sent}"
                else:
                    cleaned = clean_segment(buf, min_len=min_len, max_len=max_len)
                    if cleaned:
                        segments.append(cleaned)
                    buf = sent
            if buf:
                cleaned = clean_segment(buf, min_len=min_len, max_len=max_len)
                if cleaned:
                    segments.append(cleaned)

    return segments


def _stream_ptt_pretrain(min_len: int, max_len: int) -> Iterator[str]:
    ds = load_dataset("yuhuanstudio/PTT-pretrain-zhtw", split="train", streaming=True)
    for row in ds:
        text = row.get("text") or ""
        for seg in extract_segments_from_doc(text, is_ptt=True, min_len=min_len, max_len=max_len):
            yield seg


def _stream_ptt_gossiping(min_len: int, max_len: int) -> Iterator[str]:
    ds = load_dataset("Riyuechang/PTT-Corpus-100K_Gossiping-1400-39400", split="train", streaming=True)
    for row in ds:
        q = clean_segment(row.get("question") or "", min_len=6, max_len=max_len)
        if q:
            yield q
        a = clean_segment(row.get("answer") or "", min_len=6, max_len=max_len)
        if a:
            yield a


def _stream_c4_zhtw(min_len: int, max_len: int) -> Iterator[str]:
    ds = load_dataset("erhwenkuo/c4-chinese-zhtw", split="train", streaming=True)
    for row in ds:
        text = row.get("text") or ""
        for seg in extract_segments_from_doc(text, is_ptt=False, min_len=min_len, max_len=max_len):
            yield seg


def _is_taiwan_url(url: str) -> bool:
    try:
        host = urlsplit(url).netloc.lower().split(":", 1)[0]
    except ValueError:
        return False
    if not host:
        return False
    return any(host == dom or host.endswith("." + dom) or (dom.startswith(".") and host.endswith(dom)) for dom in _TAIWAN_HOST_SUFFIXES)


def _stream_cc_taiwan(
    min_len: int,
    max_len: int,
    max_scan: int,
    max_seconds: float,
) -> Iterator[str]:
    ds = load_dataset("jed351/Traditional-Chinese-Common-Crawl-Filtered", split="train", streaming=True)
    start = time.monotonic()
    for scanned, row in enumerate(ds, start=1):
        if scanned > max_scan or (time.monotonic() - start) > max_seconds:
            break
        url = row.get("url") or ""
        if not _is_taiwan_url(url):
            continue
        text = row.get("text") or ""
        for seg in extract_segments_from_doc(text, is_ptt=False, min_len=min_len, max_len=max_len):
            yield seg


def _collect_from_stream(
    stream: Iterator[str],
    source_name: str,
    target_count: int,
    seen: set[str],
    records: list[tuple[str, str]],
    max_total_chars: Optional[int] = None,
    current_chars: int = 0,
) -> tuple[int, int]:
    collected = 0
    chars_added = 0
    pbar = tqdm(total=target_count, desc=f"Streaming {source_name}", unit="seg")
    for seg in stream:
        if seg in seen:
            continue
        seen.add(seg)
        records.append((seg, source_name))
        collected += 1
        chars_added += len(seg)
        pbar.update(1)
        if collected >= target_count:
            break
        if max_total_chars is not None and (current_chars + chars_added) >= max_total_chars:
            break
    pbar.close()
    return collected, chars_added


def _extract_benchmark_clause(seg: str, prefer_context: bool) -> tuple[str, str] | None:
    """Extract a clean (context, pure_han_target) pair from a segment for benchmark_200."""
    # Split on natural clause punctuation while keeping delimiters in context.
    parts = re.split(r"([，、；。！？!?])", seg)
    clauses: list[tuple[str, str]] = []
    idx = 0
    while idx < len(parts):
        text_part = parts[idx].strip()
        punct = parts[idx + 1] if (idx + 1 < len(parts)) else ""
        if text_part:
            clauses.append((text_part, punct))
        idx += 2

    if prefer_context and len(clauses) >= 2:
        for i in range(1, len(clauses)):
            target = clauses[i][0].replace(" ", "")
            if 5 <= len(target) <= 22 and _ONLY_HAN_RE.match(target):
                ctx = "".join(t + p for t, p in clauses[:i])
                if 4 <= len(ctx) <= 45:
                    return ctx, target

    for text_part, _ in clauses:
        target = text_part.replace(" ", "")
        if 5 <= len(target) <= 22 and _ONLY_HAN_RE.match(target):
            return "", target

    return None


def _build_benchmark(
    candidate_records: list[tuple[str, str]],
    benchmark_size: int,
    rng: random.Random,
    curated_cases: list[tuple[str, str, str]] | None = None,
    forbidden_targets: set[str] | None = None,
) -> tuple[list[dict], set[str]]:
    """Build benchmark JSONL entries and return held-out source segment strings."""
    entries: list[dict] = []
    used_targets: set[str] = set(forbidden_targets) if forbidden_targets else set()
    held_out_segments: set[str] = set()

    def try_add(context: str, target: str, source: str, raw_seg: str | None = None) -> bool:
        if target in used_targets:
            return False
        if not (5 <= len(target) <= 22) or not _ONLY_HAN_RE.match(target):
            return False
        try:
            chars, codes = text_to_xiaohe(target, skip_unknown=False)
        except ValueError:
            return False
        if len(chars) != len(target) or len(codes) != len(target):
            return False
        used_targets.add(target)
        if raw_seg is not None:
            held_out_segments.add(raw_seg)
        entries.append(
            {
                "id": len(entries),
                "context": context,
                "target": target,
                "xiaohe": "".join(codes),
                "syllables": codes,
                "source": source,
            }
        )
        return True

    # 1. Seed curated Taiwan pronunciation & colloquial oral cases.
    cases = CURATED_TAIWAN_ORAL_CASES if curated_cases is None else curated_cases
    for ctx, tgt, src in cases:
        if len(entries) >= benchmark_size:
            break
        try_add(ctx, tgt, src)

    # 2. Sample natural clauses from held-out corpus candidates (~25% with context).
    pool = list(candidate_records)
    rng.shuffle(pool)

    target_with_context = 50
    current_with_context = sum(1 for e in entries if e["context"])

    for seg, src in pool:
        if len(entries) >= benchmark_size:
            break
        prefer_ctx = current_with_context < target_with_context
        extracted = _extract_benchmark_clause(seg, prefer_context=prefer_ctx)
        if not extracted:
            continue
        ctx, tgt = extracted
        if prefer_ctx and not ctx:
            continue
        if try_add(ctx, tgt, src, raw_seg=seg):
            if ctx:
                current_with_context += 1

    # Top up cold-start entries if context-bearing ones didn't fill remaining slots.
    if len(entries) < benchmark_size:
        for seg, src in pool:
            if len(entries) >= benchmark_size:
                break
            extracted = _extract_benchmark_clause(seg, prefer_context=False)
            if not extracted:
                continue
            ctx, tgt = extracted
            try_add(ctx, tgt, src, raw_seg=seg)

    return entries, held_out_segments


def _load_exclusions(cfg: DataPrepConfig) -> tuple[set[str], set[str]]:
    """Load prior benchmark targets and val segments to guarantee zero leakage."""
    excluded_targets: set[str] = set()
    excluded_lines: set[str] = set()

    if cfg.exclude_bench_path and cfg.exclude_bench_path.exists():
        for line in cfg.exclude_bench_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry.get("target"):
                    excluded_targets.add(entry["target"])

    if cfg.exclude_val_path and cfg.exclude_val_path.exists():
        for line in cfg.exclude_val_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                excluded_lines.add(s)

    return excluded_targets, excluded_lines


def run_data_prep(cfg: DataPrepConfig) -> dict:
    """Execute corpus streaming, cleaning, deduplication, and leakage-free splitting."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.seed)
    t0 = time.monotonic()

    excluded_targets, excluded_lines = _load_exclusions(cfg)
    seen: set[str] = set(excluded_lines)
    records: list[tuple[str, str]] = []
    total_stream_chars = 0

    if cfg.profile == "v2_tw":
        # Pure Taiwan v2 mix: ALL ptt_gossiping + ptt_pretrain + Taiwan-domain CC (NO c4_zhtw).
        _, ch_g = _collect_from_stream(
            _stream_ptt_gossiping(cfg.min_len, cfg.max_len),
            "ptt_gossiping",
            150_000,
            seen,
            records,
        )
        total_stream_chars += ch_g

        _, ch_p = _collect_from_stream(
            _stream_ptt_pretrain(cfg.min_len, cfg.max_len),
            "ptt_pretrain",
            cfg.v2_ptt_cap,
            seen,
            records,
            max_total_chars=cfg.v2_target_chars,
            current_chars=total_stream_chars,
        )
        total_stream_chars += ch_p

        remaining_segs = max(0, cfg.total_target - len(records))
        if remaining_segs > 0 and total_stream_chars < cfg.v2_target_chars:
            _, ch_cc = _collect_from_stream(
                _stream_cc_taiwan(cfg.min_len, cfg.max_len, cfg.cc_max_scan, cfg.cc_max_seconds),
                "cc_zhtw",
                remaining_segs,
                seen,
                records,
                max_total_chars=cfg.v2_target_chars,
                current_chars=total_stream_chars,
            )
            total_stream_chars += ch_cc
    else:
        ptt_target = int(cfg.total_target * 0.45)
        gossip_target = int(cfg.total_target * 0.10)
        c4_target = int(cfg.total_target * 0.25)
        cc_target = cfg.total_target - ptt_target - gossip_target - c4_target

        cc_got, _ = _collect_from_stream(
            _stream_cc_taiwan(cfg.min_len, cfg.max_len, cfg.cc_max_scan, cfg.cc_max_seconds),
            "cc_zhtw",
            cc_target,
            seen,
            records,
        )
        cc_deficit = max(0, cc_target - cc_got)

        gossip_got, _ = _collect_from_stream(
            _stream_ptt_gossiping(cfg.min_len, cfg.max_len),
            "ptt_gossiping",
            gossip_target,
            seen,
            records,
        )
        gossip_deficit = max(0, gossip_target - gossip_got)

        extra_total = cc_deficit + gossip_deficit
        ptt_target += int(extra_total * 0.65)
        c4_target += extra_total - int(extra_total * 0.65)

        ptt_got, _ = _collect_from_stream(
            _stream_ptt_pretrain(cfg.min_len, cfg.max_len),
            "ptt_pretrain",
            ptt_target,
            seen,
            records,
        )
        if ptt_got < ptt_target:
            c4_target += ptt_target - ptt_got

        _collect_from_stream(
            _stream_c4_zhtw(cfg.min_len, cfg.max_len),
            "c4_zhtw",
            c4_target,
            seen,
            records,
        )

    rng.shuffle(records)

    # Reserve a candidate pool at the front for benchmark extraction so held-out items
    # are completely disjoint from val and train.
    bench_pool_size = min(len(records) // 10, max(10_000, cfg.benchmark_size * 50))
    bench_pool = records[:bench_pool_size]
    remaining = records[bench_pool_size:]

    curated = CURATED_V2_TW_ORAL_CASES if cfg.profile == "v2_tw" else CURATED_TAIWAN_ORAL_CASES
    benchmark_entries, held_out_segs = _build_benchmark(
        bench_pool,
        cfg.benchmark_size,
        rng,
        curated_cases=curated,
        forbidden_targets=excluded_targets,
    )
    bench_targets = {e["target"] for e in benchmark_entries}
    backup_entries, backup_segs = _build_benchmark(
        [(s, src) for s, src in bench_pool if s not in held_out_segs],
        benchmark_size=300,
        rng=rng,
        curated_cases=[],
        forbidden_targets=excluded_targets | bench_targets,
    )
    all_held_out = held_out_segs | backup_segs
    all_bench_targets = excluded_targets | bench_targets | {e["target"] for e in backup_entries}
    target_re = re.compile("|".join(re.escape(t) for t in all_bench_targets)) if all_bench_targets else None

    # Add unused bench_pool items back ONLY if they don't overlap any benchmark target/segment.
    unused_pool = [
        (seg, src)
        for seg, src in bench_pool
        if seg not in all_held_out and (target_re is None or not target_re.search(seg))
    ]
    all_train_val = remaining + unused_pool
    if target_re is not None:
        all_train_val = [(seg, src) for seg, src in all_train_val if not target_re.search(seg)]
    rng.shuffle(all_train_val)

    val_records = all_train_val[: cfg.val_size]
    train_records = all_train_val[cfg.val_size :]

    train_path = cfg.output_dir / "train.txt"
    val_path = cfg.output_dir / "val.txt"
    bench_name = "benchmark_tw_200.jsonl" if cfg.profile == "v2_tw" else "benchmark_200.jsonl"
    bench_path = cfg.output_dir / bench_name

    with train_path.open("w", encoding="utf-8") as f:
        for seg, _ in train_records:
            f.write(seg + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for seg, _ in val_records:
            f.write(seg + "\n")

    with bench_path.open("w", encoding="utf-8") as f:
        for entry in benchmark_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    backup_path = cfg.output_dir / "benchmark_backup.jsonl"
    with backup_path.open("w", encoding="utf-8") as f:
        for entry in backup_entries:
            if entry["target"] not in bench_targets:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    source_counts = Counter(src for _, src in train_records + val_records)
    total_chars = sum(len(seg) for seg, _ in train_records + val_records)
    stats = {
        "profile": cfg.profile,
        "train_segments": len(train_records),
        "val_segments": len(val_records),
        "benchmark_entries": len(benchmark_entries),
        "benchmark_with_context": sum(1 for e in benchmark_entries if e["context"]),
        "excluded_v1_targets": len(excluded_targets),
        "excluded_v1_val_lines": len(excluded_lines),
        "total_chars": total_chars,
        "wall_clock_sec": round(time.monotonic() - t0, 2),
        "source_counts": dict(source_counts),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "bench_path": str(bench_path),
    }
    stats_path = cfg.output_dir / "data_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare zh-TW training, validation, and benchmark datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--profile", choices=("v1", "v2_tw"), default="v1")
    parser.add_argument("--total-target", type=int, default=None)
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--benchmark-size", type=int, default=200)
    parser.add_argument("--cc-max-scan", type=int, default=None)
    parser.add_argument("--cc-max-seconds", type=float, default=None)
    parser.add_argument("--v2-ptt-cap", type=int, default=1_500_000)
    parser.add_argument("--v2-target-chars", type=int, default=125_000_000)
    parser.add_argument("--exclude-bench", type=Path, default=None)
    parser.add_argument("--exclude-val", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_v2 = args.profile == "v2_tw"
    cfg = DataPrepConfig(
        output_dir=args.output_dir,
        profile=args.profile,
        total_target=args.total_target if args.total_target is not None else (2_250_000 if is_v2 else 700_000),
        val_size=args.val_size if args.val_size is not None else (3_000 if is_v2 else 2_000),
        benchmark_size=args.benchmark_size,
        cc_max_scan=args.cc_max_scan if args.cc_max_scan is not None else (4_000_000 if is_v2 else 350_000),
        cc_max_seconds=args.cc_max_seconds if args.cc_max_seconds is not None else (420.0 if is_v2 else 90.0),
        v2_ptt_cap=args.v2_ptt_cap,
        v2_target_chars=args.v2_target_chars,
        exclude_bench_path=args.exclude_bench if args.exclude_bench is not None else (Path("data/benchmark_200.jsonl") if is_v2 else None),
        exclude_val_path=args.exclude_val if args.exclude_val is not None else (Path("data/val.txt") if is_v2 else None),
        seed=args.seed,
    )
    stats = run_data_prep(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
