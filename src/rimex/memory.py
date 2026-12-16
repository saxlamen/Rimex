"""Lightweight persistent FastMemory layer with exponential recency decay."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Optional


class FastMemory:
    """Persistent user phrase memory keyed by continuous Xiaohe keystreams."""

    def __init__(
        self,
        path: Optional[Path] = None,
        half_life_days: float = 7.0,
        base_boost: float = 12.0,
    ) -> None:
        self.path = path
        self.half_life_seconds = half_life_days * 86400.0
        self.base_boost = base_boost
        # keys -> {phrase: {"count": int, "last_ts": float}}
        self._entries: dict[str, dict[str, dict[str, float | int]]] = {}
        if path is not None and path.exists():
            self.load(path)

    def _compute_boost(self, count: int, last_ts: float, now: float) -> float:
        age = max(0.0, now - last_ts)
        decay = 0.5 ** (age / self.half_life_seconds) if self.half_life_seconds > 0 else 1.0
        return (self.base_boost + 2.0 * math.log1p(max(1, count))) * decay

    def record(self, keys: str, phrase: str, now: Optional[float] = None) -> None:
        """Record or reinforce ``(keys -> phrase)`` in fast memory and persist if path is set."""
        norm_keys = keys.strip().lower()
        clean_phrase = phrase.strip()
        if not norm_keys or not clean_phrase:
            return
        ts = time.time() if now is None else float(now)
        bucket = self._entries.setdefault(norm_keys, {})
        prev = bucket.get(clean_phrase)
        prev_count = int(prev["count"]) if prev is not None else 0
        bucket[clean_phrase] = {"count": prev_count + 1, "last_ts": ts}
        if self.path is not None:
            self.save()

    def delete(self, phrase: str) -> int:
        """Delete all memory entries matching ``phrase``. Returns number of removed entries."""
        target = phrase.strip()
        removed = 0
        empty_keys: list[str] = []
        for k, bucket in self._entries.items():
            if target in bucket:
                del bucket[target]
                removed += 1
                if not bucket:
                    empty_keys.append(k)
        for k in empty_keys:
            del self._entries[k]
        if removed > 0 and self.path is not None:
            self.save()
        return removed

    def lookup(self, keys: str, now: Optional[float] = None) -> list[tuple[str, float]]:
        """Return ``(phrase, boost)`` pairs for ``keys`` sorted descending by boost."""
        norm_keys = keys.strip().lower()
        bucket = self._entries.get(norm_keys)
        if not bucket:
            return []
        ts = time.time() if now is None else float(now)
        scored = [
            (phrase, self._compute_boost(int(meta["count"]), float(meta["last_ts"]), ts))
            for phrase, meta in bucket.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def list_all(self, now: Optional[float] = None) -> list[dict]:
        """Return all saved entries sorted by most recent timestamp first."""
        ts = time.time() if now is None else float(now)
        rows: list[dict] = []
        for keys, bucket in self._entries.items():
            for phrase, meta in bucket.items():
                cnt = int(meta["count"])
                last_ts = float(meta["last_ts"])
                rows.append(
                    {
                        "keys": keys,
                        "phrase": phrase,
                        "count": cnt,
                        "last_ts": last_ts,
                        "boost": round(self._compute_boost(cnt, last_ts, ts), 3),
                    }
                )
        rows.sort(key=lambda r: (-r["last_ts"], r["keys"], r["phrase"]))
        return rows

    def save(self, path: Optional[Path] = None) -> None:
        target = path or self.path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self._entries, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: Optional[Path] = None) -> None:
        target = path or self.path
        if target is None or not target.exists():
            self._entries = {}
            return
        raw = json.loads(target.read_text(encoding="utf-8"))
        self._entries = {
            str(k): {
                str(p): {"count": int(m["count"]), "last_ts": float(m["last_ts"])}
                for p, m in bucket.items()
            }
            for k, bucket in raw.items()
        }
