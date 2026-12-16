"""v0.2.0 RMXA asset builders (standalone extension module).

Provides:
- ``build_toned_xiaohe_index``: ``(xiaohe_code, tone) -> list[token_id]``
  using ``pypinyin`` ``Style.TONE3`` plus Taiwan Mandarin tone overrides,
  for Zhuyin (注音) tone-constrained decoding.
- ``build_english_wordlist``: clean ~8,000-word sorted English + Taiwan tech/daily
  wordlist with smart casing and ``u16`` frequency weights for ``EnglishEngine``.
- Compact binary serializers matching ``rust/crates/rimex-core/src/english.rs``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
import struct
from typing import Iterable
import unicodedata

from opencc import OpenCC
from pypinyin import Style, pinyin as pypinyin_pinyin

from rimex.shuangpin import is_valid_xiaohe, normalize_pinyin, pinyin_to_xiaohe

_T2S = OpenCC("t2s")
_HAN_CHAR_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]$")
_HAN_SPAN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")
_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,17}")

# Taiwan Mandarin (國語) toned readings per character.
# Listed in priority order; first reading is preferred Taiwan standard/colloquial.
TAIWAN_CHAR_TONE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "垃": ("le4", "la1", "la4"),
    "圾": ("se4", "ji1"),
    "星": ("xing1",),
    "期": ("qi2", "qi1"),
    "品": ("pin3",),
    "質": ("zhi2", "zhi4"),
    "頭": ("tou2",),
    "髮": ("fa3", "fa4"),
    "企": ("qi4", "qi3"),
    "業": ("ye4",),
    "研": ("yan2",),
    "究": ("jiu4", "jiu1"),
    "因": ("yin1",),
    "為": ("wei4", "wei2"),
    "和": ("han4", "he2", "he4", "huo2", "huo4", "hu2"),
    "誰": ("shei2", "shui2"),
    "喔": ("o1", "o4", "o2", "wo1"),
    "哦": ("o2", "o4", "o1", "e2"),
    "欸": ("ei2", "ei4", "ei1", "ei3", "ai1", "ai3", "ai4"),
    "誒": ("ei2", "ei4", "ei1", "ei3"),
    "姊": ("jie3", "zi3"),
    "步": ("bu4",),
    "驟": ("zou4", "zhou4"),
    "發": ("fa1", "fa4"),
    "酵": ("xiao4", "jiao4"),
    "括": ("gua1", "kuo4"),
    "號": ("hao4", "hao2"),
    "骰": ("shai3", "tou2"),
    "子": ("zi3", "zi5"),
    "堤": ("ti2", "di1"),
    "防": ("fang2",),
    "攜": ("xi1", "xie2"),
    "帶": ("dai4",),
    "熟": ("shou2", "shu2"),
    "的": ("de5", "di4", "di2", "di1"),
    "地": ("di4", "de5"),
    "得": ("de2", "de5", "dei3"),
    "了": ("le5", "liao3", "liao4"),
    "著": ("zhe5", "zhao2", "zhao1", "zhuo2", "zhu4"),
    "微": ("wei2", "wei1"),
    "綜": ("zong4", "zong1"),
    "觸": ("chu4",),
    "液": ("ye4",),
    "呆": ("dai1", "ai2"),
    "崖": ("ya2", "yai2"),
    "血": ("xie3", "xue4"),
    "削": ("xiao1", "xue4"),
    "波": ("bo1",),
    "蝸": ("gua1", "wo1"),
    "曝": ("pu4", "bao4"),
    "載": ("zai4", "zai3"),
    "滑": ("hua2",),
    "稽": ("ji1", "qi3"),
    "從": ("cong2",),
    "庇": ("bi4",),
    "泌": ("mi4",),
    "械": ("xie4",),
    "逮": ("dai4", "dai3"),
    "軟": ("ruan3",),
    "說": ("shuo1", "shui4"),
    "角": ("jiao3", "jue2"),
    "蛤": ("ha2", "ge2"),
    "這": ("zhe4", "zhei4"),
    "那": ("na4", "nei4", "na3"),
    "哪": ("na3", "nei3", "ne5"),
    "嗎": ("ma5", "ma2", "ma3"),
    "嘛": ("ma5",),
    "呢": ("ne5", "ni2"),
    "吧": ("ba5", "ba1"),
    "啦": ("la5", "la1"),
    "呀": ("ya5", "ya1"),
    "耶": ("ye1", "ye5", "ye2"),
    "啥": ("sha2",),
    "嗯": ("en1", "en2", "en3", "en4", "en5"),
    "咧": ("lie5", "lie1", "lie3"),
    "囉": ("luo5", "luo1"),
    "齁": ("hou1",),
    "吼": ("hou3", "hou1"),
    "什": ("shen2", "shi2"),
    "麼": ("me5", "mo2"),
    "沒": ("mei2", "mo4"),
    "便": ("pian2", "bian4"),
    "宜": ("yi2",),
    "給": ("gei3", "ji3"),
    "還": ("hai2", "huan2"),
    "都": ("dou1", "du1"),
    "行": ("xing2", "hang2"),
    "樂": ("le4", "yue4"),
    "長": ("chang2", "zhang3"),
    "重": ("zhong4", "chong2"),
    "覺": ("jue2", "jiao4"),
    "﨑": ("qi2",),
}

# Phrase-level Taiwan toned overrides for empirical corpus frequency weighting.
TAIWAN_PHRASE_TONE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "垃圾": ("le4", "se4"),
    "星期": ("xing1", "qi2"),
    "品質": ("pin3", "zhi2"),
    "頭髮": ("tou2", "fa3"),
    "企業": ("qi4", "ye4"),
    "研究": ("yan2", "jiu4"),
    "因為": ("yin1", "wei4"),
    "大姊": ("da4", "jie3"),
    "步驟": ("bu4", "zou4"),
    "發酵": ("fa1", "xiao4"),
    "括號": ("gua1", "hao4"),
    "骰子": ("shai3", "zi5"),
    "堤防": ("ti2", "fang2"),
    "攜帶": ("xi1", "dai4"),
    "很熟": ("hen3", "shou2"),
    "目的": ("mu4", "di4"),
    "的確": ("di2", "que4"),
    "慢慢地": ("man4", "man4", "de5"),
    "誰知道": ("shei2", "zhi1", "dao4"),
    "便宜": ("pian2", "yi2"),
    "微軟": ("wei2", "ruan3"),
    "流血": ("liu2", "xie3"),
    "下載": ("xia4", "zai4"),
}

# Curated smart-cased tech/daily core entries matching rust/crates/rimex-core/src/english.rs.
CORE_ENGLISH_WORDS: tuple[tuple[str, int], ...] = (
    ("API", 65000),
    ("PR", 64500),
    ("GitHub", 64000),
    ("OK", 65000),
    ("PDF", 63500),
    ("SQL", 63000),
    ("AI", 64800),
    ("LLM", 63000),
    ("CPU", 62500),
    ("GPU", 62500),
    ("RAM", 62000),
    ("UI", 62500),
    ("UX", 62000),
    ("Rust", 62000),
    ("Python", 63000),
    ("Docker", 62000),
    ("Linux", 62000),
    ("Windows", 62000),
    ("macOS", 61500),
    ("iOS", 61500),
    ("LINE", 64000),
    ("Chrome", 61500),
    ("Excel", 61500),
    ("Word", 61000),
    ("PPT", 61500),
    ("Teams", 61000),
    ("Slack", 61000),
    ("Google", 63500),
    ("TypeScript", 61000),
    ("JavaScript", 61000),
    ("React", 61000),
    ("JSON", 62000),
    ("HTTP", 61000),
    ("HTTPS", 61000),
    ("SSH", 61500),
    ("VPN", 61500),
    ("Wi-Fi", 61000),
    ("wifi", 60500),
    ("USB", 62000),
    ("FYI", 60500),
    ("ASAP", 60500),
    ("ETA", 60000),
    ("TBD", 60000),
    ("KPI", 60500),
    ("CEO", 60000),
    ("PM", 61500),
    ("QA", 61000),
    ("RD", 61000),
    ("merge", 59000),
    ("commit", 59000),
    ("branch", 58500),
    ("deploy", 59000),
    ("review", 59500),
    ("meeting", 60000),
    ("update", 60000),
    ("check", 60000),
    ("confirm", 59000),
    ("test", 60000),
    ("bug", 59500),
    ("fix", 59500),
    ("git", 60500),
    ("wait", 58500),
    ("todo", 59000),
    ("note", 59000),
    ("file", 59500),
    ("link", 59500),
    ("email", 60000),
    ("login", 59500),
    ("token", 59500),
    ("cache", 58500),
    ("model", 59500),
    ("server", 59500),
    ("client", 58500),
    ("build", 59500),
    ("release", 59000),
    ("issue", 59000),
    ("make", 58000),
    ("code", 60000),
    ("Android", 59000),
    ("iPhone", 59500),
    ("iPad", 58500),
    ("Apple", 59000),
    ("Microsoft", 58500),
    ("NVIDIA", 59000),
    ("AMD", 58000),
    ("Intel", 58000),
    ("TSMC", 58500),
    ("AWS", 59000),
    ("GCP", 58000),
    ("Azure", 57500),
    ("Kubernetes", 57500),
    ("k8s", 58000),
    ("GitLab", 57500),
    ("Jira", 57500),
    ("Notion", 58500),
    ("Figma", 58000),
    ("Discord", 58500),
    ("Telegram", 58000),
    ("Zoom", 58000),
    ("Gmail", 58500),
    ("Outlook", 57500),
    ("YouTube", 59500),
    ("Facebook", 58000),
    ("Instagram", 58000),
    ("PTT", 59000),
    ("FB", 58500),
    ("IG", 58500),
    ("VSCode", 58500),
    ("Cursor", 58000),
    ("Claude", 58500),
    ("Gemini", 58500),
    ("GPT", 59000),
    ("OpenAI", 58500),
    ("CUDA", 58000),
    ("PyTorch", 58000),
    ("ONNX", 56500),
    ("LoRA", 57000),
    ("RAG", 57500),
    ("MCP", 57000),
    ("SDK", 58000),
    ("IDE", 58000),
    ("CLI", 58500),
    ("GUI", 57500),
    ("OS", 58500),
    ("DB", 58500),
    ("NoSQL", 55500),
    ("Redis", 57000),
    ("MongoDB", 56000),
    ("PostgreSQL", 56500),
    ("MySQL", 57000),
    ("SQLite", 56500),
    ("Nginx", 56500),
    ("Ubuntu", 57500),
    ("Debian", 56000),
    ("Fedora", 56000),
    ("Bash", 57500),
    ("Zsh", 56000),
    ("Vim", 57000),
    ("Cargo", 57500),
    ("rustc", 56500),
    ("crate", 56500),
    ("pytest", 57500),
    ("pip", 57500),
    ("venv", 57500),
    ("Node", 57500),
    ("npm", 58000),
    ("pnpm", 56500),
    ("yarn", 56000),
    ("Vite", 56500),
    ("Vue", 57500),
    ("Next.js", 56500),
    ("Tailwind", 56000),
    ("Golang", 56500),
    ("Java", 58000),
    ("Kotlin", 56500),
    ("Swift", 57000),
    ("PHP", 56500),
    ("HTML", 58500),
    ("CSS", 58500),
    ("URL", 59500),
    ("DNS", 58000),
    ("IP", 59000),
    ("TCP", 57500),
    ("UDP", 57000),
    ("TLS", 57000),
    ("SSL", 57000),
    ("OAuth", 57000),
    ("JWT", 57500),
    ("CORS", 56500),
    ("REST", 57500),
    ("gRPC", 56500),
    ("GraphQL", 56500),
    ("YAML", 57500),
    ("TOML", 57000),
    ("XML", 57500),
    ("CSV", 58500),
    ("Markdown", 57500),
    ("PNG", 58000),
    ("JPG", 58000),
    ("JPEG", 57000),
    ("SVG", 57500),
    ("GIF", 57500),
    ("MP4", 58000),
    ("ZIP", 58000),
    ("SSD", 58500),
    ("HDD", 57000),
    ("NVMe", 57000),
    ("FPS", 58000),
    ("DPI", 56500),
    ("4K", 57500),
    ("PS5", 58000),
    ("Switch", 57500),
    ("Steam", 58000),
    ("XD", 58500),
    ("orz", 57000),
    ("CP", 57500),
    ("NT", 57500),
    ("po", 58000),
    ("id", 58500),
    ("VIP", 57500),
    ("NBA", 57500),
    ("DVD", 56500),
    ("hello", 58000),
    ("thanks", 58000),
    ("sorry", 58000),
    ("please", 57500),
    ("yes", 58000),
    ("bye", 57500),
    ("btw", 57500),
    ("tldr", 56500),
    ("wfh", 57500),
    ("pto", 56500),
    ("eod", 56500),
    ("poc", 57500),
    ("mvp", 57500),
    ("sla", 56500),
    ("roi", 56500),
    ("okr", 56500),
    ("HR", 58000),
)

_TAIWAN_TECH_ALLOWLIST: frozenset[str] = frozenset(
    {
        "xd", "ptt", "orz", "po", "cp", "nt", "fb", "ig", "ps4", "ps5", "win10",
        "win11", "macos", "ios", "tsmc", "k8s", "ssd", "hdd", "nvme", "ram", "cpu",
        "gpu", "wifi", "usb", "hdmi", "rgb", "fps", "dpi", "hdr", "api", "sdk",
        "cli", "gui", "ide", "llm", "rag", "mcp", "lora", "onnx", "cuda", "pytorch",
        "vscode", "github", "gitlab", "npm", "pnpm", "pip", "venv", "pytest",
        "rustc", "json", "yaml", "toml", "xml", "csv", "html", "css", "sql",
        "nosql", "http", "https", "ssh", "vpn", "dns", "tcp", "udp", "tls", "ssl",
        "jwt", "cors", "rest", "grpc", "graphql", "oauth", "pdf", "png", "jpg",
        "jpeg", "svg", "gif", "mp4", "mp3", "wav", "zip", "line", "slack", "teams",
        "zoom", "gmail", "outlook", "youtube", "steam", "switch", "iphone", "ipad",
        "android", "pixel", "google", "apple", "microsoft", "nvidia", "amd", "intel",
        "aws", "gcp", "azure", "docker", "linux", "ubuntu", "debian", "fedora",
        "bash", "zsh", "vim", "nvim", "golang", "typescript", "javascript", "react",
        "vue", "svelte", "tailwind", "vite", "todo", "tldr", "wfh", "pto", "eod",
        "ooo", "fyi", "asap", "eta", "tbd", "kpi", "ceo", "pm", "qa", "rd", "hr",
        "ok", "btw", "vip", "nba", "dvd", "app", "apps", "ui", "ux", "ai", "pr",
        "url", "ip", "os", "db", "id", "vs", "dev", "prod", "ops", "devops", "sre",
    }
)


def _parse_toned_pinyin(raw_py: str) -> tuple[str, int] | None:
    """Parse ``pypinyin`` ``TONE3`` string into ``(xiaohe_code, tone_1_to_5)``."""
    s = raw_py.strip().lower()
    if not s:
        return None
    if s[-1] in ("1", "2", "3", "4", "5"):
        tone = int(s[-1])
        base = s[:-1]
    else:
        tone = 5
        base = s
    try:
        code = pinyin_to_xiaohe(normalize_pinyin(base))
    except ValueError:
        return None
    if not is_valid_xiaohe(code):
        return None
    return code, tone


def _sample_toned_corpus_counts(
    train_sample_path: Path,
    max_lines: int = 40_000,
) -> Counter[tuple[str, int, str]]:
    """Sample empirical ``(xiaohe_code, tone, char)`` counts from a text corpus."""
    counts: Counter[tuple[str, int, str]] = Counter()
    max_phrase_len = max((len(p) for p in TAIWAN_PHRASE_TONE_OVERRIDES), default=1)

    with train_sample_path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if idx >= max_lines:
                break
            for match in _HAN_SPAN_RE.finditer(line):
                span = match.group(0)
                q = _T2S.convert(span)
                if len(q) != len(span):
                    q = span
                raw = pypinyin_pinyin(
                    q,
                    style=Style.TONE3,
                    heteronym=False,
                    neutral_tone_with_five=True,
                    errors="default",
                )
                toned = [item[0] for item in raw]
                for i, ch in enumerate(span):
                    if ch in TAIWAN_CHAR_TONE_OVERRIDES:
                        toned[i] = TAIWAN_CHAR_TONE_OVERRIDES[ch][0]

                n = len(span)
                i = 0
                while i < n:
                    matched = 0
                    for length in range(min(max_phrase_len, n - i), 1, -1):
                        sub = span[i : i + length]
                        if sub in TAIWAN_PHRASE_TONE_OVERRIDES:
                            toned[i : i + length] = list(TAIWAN_PHRASE_TONE_OVERRIDES[sub])
                            matched = length
                            break
                    i += matched if matched > 0 else 1

                for ch, raw_py in zip(span, toned):
                    parsed = _parse_toned_pinyin(raw_py)
                    if parsed is not None:
                        code, tone = parsed
                        counts[(code, tone, ch)] += 1
    return counts


def build_toned_xiaohe_index(
    vocab_chars: Iterable[str],
    train_sample_path: str | Path | None = None,
    max_sample_lines: int = 40_000,
) -> dict[tuple[str, int], list[int]]:
    """Build ``(xiaohe_code, tone) -> list[token_id]`` for tones ``1..5``.

    Guarantees every Han character in ``vocab_chars`` (indexed by its position ``token_id``)
    has its valid Taiwan-toned readings included (including heteronyms and Taiwan tone overrides).
    """
    vocab_list = list(vocab_chars)
    corpus_counts: Counter[tuple[str, int, str]] = Counter()
    if train_sample_path is not None:
        p = Path(train_sample_path)
        if p.is_file():
            corpus_counts = _sample_toned_corpus_counts(p, max_lines=max_sample_lines)

    raw_index: dict[tuple[str, int], list[tuple[int, int, str]]] = defaultdict(list)
    seen_triples: set[tuple[str, int, int]] = set()

    for tok_id, ch in enumerate(vocab_list):
        if not _HAN_CHAR_RE.match(ch):
            continue

        query_ch = unicodedata.normalize("NFKC", ch)
        candidates: list[str] = []
        if ch in TAIWAN_CHAR_TONE_OVERRIDES:
            candidates.extend(TAIWAN_CHAR_TONE_OVERRIDES[ch])
        elif query_ch in TAIWAN_CHAR_TONE_OVERRIDES:
            candidates.extend(TAIWAN_CHAR_TONE_OVERRIDES[query_ch])

        # Try Traditional character (and NFKC normalized form) first, then Simplified fallback.
        for probe in (ch, query_ch) if query_ch != ch else (ch,):
            py_items = pypinyin_pinyin(
                probe,
                style=Style.TONE3,
                heteronym=True,
                neutral_tone_with_five=True,
                errors="ignore",
            )
            if py_items and py_items[0]:
                candidates.extend(py_items[0])

        if not candidates or all(_parse_toned_pinyin(c) is None for c in candidates):
            sim = _T2S.convert(query_ch)
            if sim and sim != query_ch:
                sim_items = pypinyin_pinyin(
                    sim,
                    style=Style.TONE3,
                    heteronym=True,
                    neutral_tone_with_five=True,
                    errors="ignore",
                )
                if sim_items and sim_items[0]:
                    candidates.extend(sim_items[0])

        # Primary modern reading (always preserved even if empirical filter runs).
        primary_cts: set[tuple[str, int]] = set()
        if ch in TAIWAN_CHAR_TONE_OVERRIDES:
            for raw_py in TAIWAN_CHAR_TONE_OVERRIDES[ch]:
                parsed = _parse_toned_pinyin(raw_py)
                if parsed is not None:
                    primary_cts.add(parsed)
        elif query_ch in TAIWAN_CHAR_TONE_OVERRIDES:
            for raw_py in TAIWAN_CHAR_TONE_OVERRIDES[query_ch]:
                parsed = _parse_toned_pinyin(raw_py)
                if parsed is not None:
                    primary_cts.add(parsed)
        else:
            prim = pypinyin_pinyin(
                query_ch,
                style=Style.TONE3,
                heteronym=False,
                neutral_tone_with_five=True,
                errors="ignore",
            )
            if prim and prim[0]:
                parsed = _parse_toned_pinyin(prim[0][0])
                if parsed is not None:
                    primary_cts.add(parsed)

        # Add phrase-derived toned readings if any override uses this char.
        for phrase, readings in TAIWAN_PHRASE_TONE_OVERRIDES.items():
            for pch, p_read in zip(phrase, readings):
                if pch == query_ch:
                    candidates.append(p_read)
                    parsed = _parse_toned_pinyin(p_read)
                    if parsed is not None:
                        primary_cts.add(parsed)

        char_pairs: list[tuple[str, int, int]] = []
        seen_ct: set[tuple[str, int]] = set()
        for idx, raw_py in enumerate(candidates):
            parsed = _parse_toned_pinyin(raw_py)
            if parsed is None:
                continue
            code, tone = parsed
            if (code, tone) not in seen_ct:
                seen_ct.add((code, tone))
                # Priority boost for primary Taiwan override readings.
                is_primary_tw = (
                    ch in TAIWAN_CHAR_TONE_OVERRIDES or query_ch in TAIWAN_CHAR_TONE_OVERRIDES
                ) and idx == 0
                boost = 10_000 if is_primary_tw else (1_000 if idx < 2 else 0)
                char_pairs.append((code, tone, boost))

        # Safety fallback: if a rare Han char had no valid reading, try neutral/tone-1 via NORMAL style.
        if not char_pairs:
            norm_items = pypinyin_pinyin(
                query_ch, style=Style.NORMAL, heteronym=True, errors="ignore"
            )
            if norm_items and norm_items[0]:
                for raw_py in norm_items[0]:
                    parsed = _parse_toned_pinyin(raw_py + "1")
                    if parsed is not None:
                        code, tone = parsed
                        char_pairs.append((code, tone, 0))
                        primary_cts.add((code, tone))
                        break

        # Corpus calibration: filter archaic classical tone ghosts on common characters
        # (e.g., 主 -> zhu4) while preserving primary readings, Taiwan overrides, and rare chars.
        if corpus_counts and len(char_pairs) > 1:
            total_emp = sum(corpus_counts.get((c, t, ch), 0) for c, t, _ in char_pairs)
            if total_emp >= 20:
                filtered = [
                    (c, t, b)
                    for (c, t, b) in char_pairs
                    if (c, t) in primary_cts
                    or (
                        corpus_counts.get((c, t, ch), 0) >= 3
                        and (corpus_counts.get((c, t, ch), 0) / total_emp) >= 0.005
                    )
                ]
                if filtered:
                    char_pairs = filtered

        for code, tone, boost in char_pairs:
            triple = (code, tone, tok_id)
            if triple in seen_triples:
                continue
            seen_triples.add(triple)
            emp = corpus_counts.get((code, tone, ch), 0)
            score = emp + boost
            raw_index[(code, tone)].append((-score, tok_id, ch))

    result: dict[tuple[str, int], list[int]] = {}
    for key, items in raw_index.items():
        # Sort by highest empirical/priority score, then lower vocab token_id (vocab is freq-sorted).
        items.sort(key=lambda x: (x[0], x[1]))
        result[key] = [tok_id for _, tok_id, _ in items]
    return result


def serialize_toned_xiaohe_index(index: dict[tuple[str, int], list[int]]) -> bytes:
    """Serialize ``(xiaohe_code, tone) -> list[token_id]`` to compact binary bytes.

    Format:
    - ``u32 entry_count``
    - For each sorted entry: ``[2-byte ASCII code, u8 tone, u16 tok_count, u32 tok_id...]``
    """
    items = sorted(index.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    buf = bytearray()
    buf.extend(struct.pack("<I", len(items)))
    for (code, tone), tok_ids in items:
        code_bytes = code.encode("ascii")
        if len(code_bytes) != 2 or not (1 <= tone <= 5):
            continue
        buf.extend(code_bytes)
        buf.append(tone)
        buf.extend(struct.pack("<H", len(tok_ids)))
        for tid in tok_ids:
            buf.extend(struct.pack("<I", tid))
    return bytes(buf)


def build_english_wordlist(
    target_size: int = 8000,
    train_sample_path: str | Path | None = None,
    dict_path: str | Path | None = "/usr/share/dict/words",
    max_corpus_lines: int = 150_000,
) -> list[tuple[str, int]]:
    """Build a sorted ``(word, u16_freq)`` English + Taiwan tech/daily wordlist.

    Combines:
    1. Curated smart-cased tech/daily acronyms & core words.
    2. High-frequency English words observed in ``train_sample_path`` (filtered against
       a standard dictionary or Taiwan tech allowlist to avoid corpus noise).
    3. Clean common English dictionary words from ``dict_path`` (offline) up to ``target_size``.
    """
    if target_size <= 0:
        return []

    # Map lowercase_key -> (canonical_cased_word, u16_freq)
    selected: dict[str, tuple[str, int]] = {}
    for word, freq in CORE_ENGLISH_WORDS:
        selected[word.lower()] = (word, max(1, min(65535, int(freq))))

    # Load offline dictionary vocabulary for clean English validation & supplement.
    dict_words: list[str] = []
    dict_set: set[str] = set()
    if dict_path is not None:
        dp = Path(dict_path)
        if dp.is_file():
            with dp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    w = line.strip()
                    if 2 <= len(w) <= 14 and w.isascii() and w.isalpha() and w.islower():
                        dict_words.append(w)
                        dict_set.add(w)

    # Extract high-frequency English tokens from Taiwan corpus if provided.
    corpus_counts: Counter[str] = Counter()
    corpus_casing: dict[str, Counter[str]] = defaultdict(Counter)
    if train_sample_path is not None:
        tp = Path(train_sample_path)
        if tp.is_file():
            with tp.open("r", encoding="utf-8", errors="ignore") as f:
                for idx, line in enumerate(f):
                    if idx >= max_corpus_lines:
                        break
                    for match in _EN_WORD_RE.finditer(line):
                        raw = match.group(0)
                        low = raw.lower()
                        if len(low) < 2 or len(low) > 16:
                            continue
                        if not any(ch.isalpha() for ch in low):
                            continue
                        # Keep word if it is a known English word or in Taiwan tech allowlist.
                        if (not dict_set or low in dict_set) or (low in _TAIWAN_TECH_ALLOWLIST):
                            corpus_counts[low] += 1
                            corpus_casing[low][raw] += 1

    if corpus_counts:
        max_cnt = corpus_counts.most_common(1)[0][1]
        for low, cnt in corpus_counts.most_common(target_size * 2):
            if len(selected) >= target_size:
                break
            if low in selected:
                continue
            if cnt < 2 and low not in _TAIWAN_TECH_ALLOWLIST:
                continue
            # Scale empirical count into [5000, 54000] below curated core entries.
            scaled = 5000 + int(49000 * (cnt / max(max_cnt, 1)) ** 0.5)
            freq = max(5000, min(54000, scaled))
            # Pick smart casing if uppercase/mixed was strongly dominant, else lowercase.
            top_raw, top_raw_cnt = corpus_casing[low].most_common(1)[0]
            disp = top_raw if (top_raw != low and top_raw_cnt >= cnt * 0.7 and len(low) <= 6) else low
            selected[low] = (disp, freq)

    # Supplement with clean common English words from offline dictionary up to target_size.
    if len(selected) < target_size and dict_words:
        # Prefer medium-length everyday words (3..10 chars) before long words.
        dict_words.sort(key=lambda w: (0 if 3 <= len(w) <= 8 else (1 if len(w) <= 11 else 2), len(w), w))
        for w in dict_words:
            if len(selected) >= target_size:
                break
            if w in selected:
                continue
            # Assign modest baseline frequency descending slightly with word length.
            freq = max(500, 3000 - len(w) * 150)
            selected[w] = (w, freq)

    entries = sorted(selected.items(), key=lambda kv: kv[0])[:target_size]
    return [(disp, freq) for _, (disp, freq) in entries]


def serialize_english_wordlist_binary(entries: list[tuple[str, int]]) -> bytes:
    """Serialize ``list[(word, freq_u16)]`` to the exact binary format read by
    ``EnglishEngine::from_binary`` in ``rust/crates/rimex-core/src/english.rs``.
    """
    buf = bytearray()
    valid_records: list[tuple[bytes, int]] = []
    for word, freq in entries:
        b = word.encode("ascii", errors="ignore")
        if not b or len(b) > 255:
            continue
        f_clamped = max(0, min(65535, int(freq)))
        valid_records.append((b, f_clamped))

    buf.extend(struct.pack("<I", len(valid_records)))
    for b, f_clamped in valid_records:
        buf.append(len(b))
        buf.extend(struct.pack("<H", f_clamped))
        buf.extend(b)
    return bytes(buf)
