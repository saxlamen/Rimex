"""Tests for the generated Boshiamy golden core (``exports/boshiamy.tsv``)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "build_boshiamy_golden", Path("tools/build_boshiamy_golden.py")
)
assert _spec is not None and _spec.loader is not None
_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_builder)
parse_ibus_table = _builder.parse_ibus_table
select_golden_core = _builder.select_golden_core

GOLDEN = Path("exports/boshiamy.tsv")


def _load_golden() -> list[tuple[str, str]]:
    assert GOLDEN.exists(), "run tools/build_boshiamy_golden.py first"
    rows: list[tuple[str, str]] = []
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        code, char = line.split("\t")
        rows.append((code, char))
    return rows


def test_golden_core_is_one_to_one_and_well_formed() -> None:
    rows = _load_golden()
    assert len(rows) > 10_000
    # Code -> char must be 1:1 (zero homocodes) in the golden core.
    assert len({code for code, _ in rows}) == len(rows)
    assert all(code.isalpha() and code.isascii() and 1 <= len(code) <= 5 for code, _ in rows)
    assert all(len(char) == 1 for _, char in rows)
    # All 26 single-key short codes present.
    assert {code for code, _ in rows if len(code) == 1} == set("abcdefghijklmnopqrstuvwxyz")
    # Spot-check canonical codes.
    assert ("sa", "小") in rows
    assert ("nvnf", "鶴") in rows
    assert ("u", "以") in rows
    assert ("pdna", "的") in rows


def test_golden_core_vocab_coverage() -> None:
    vocab = json.loads(Path("data_v2/vocab.json").read_text(encoding="utf-8"))["itos"]
    han = {t for t in vocab if len(t) == 1 and "\u4e00" <= t <= "\u9fff"}
    covered = {char for _, char in _load_golden() if char in han}
    assert len(covered) / len(han) >= 0.985


def test_select_golden_core_rule() -> None:
    rows = [
        ("sa", "小", "100"),  # canonical full code: keep
        ("dn", "大", "100"),  # canonical short code: keep
        ("d", "的", "99"),  # single-key: keep
        ("dn", "僉", "97"),  # generated alternate: drop
        ("d", "寸", "98"),  # generated alternate: drop
        ("d", "史", "0"),  # `d` fallback dump: drop
    ]
    assert select_golden_core(rows) == [("d", "的"), ("dn", "大"), ("sa", "小")]


def test_parse_ibus_table_requires_begin_table(tmp_path: Path) -> None:
    p = tmp_path / "t.txt"
    p.write_text("junk\nBEGIN_TABLE\nsa\t小\t100\n", encoding="utf-8")
    assert parse_ibus_table(p) == [("sa", "小", "100")]
