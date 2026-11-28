"""Starter buggy CLI log pipeline."""

from __future__ import annotations

import json
from typing import Any, Iterable


def process_log_stream(lines: Iterable[str], min_level: str = "INFO", group_by: str = "service") -> dict[str, Any]:
    counts: dict[str, int] = {}
    total = 0
    for line in lines:
        obj = json.loads(line)
        total += 1
        key = obj[group_by]
        counts[key] = counts.get(key, 0) + 1
    return {
        "total_valid": total,
        "matched": total,
        "malformed_lines": 0,
        "counts_by_group": counts,
    }


def main(argv: list[str] | None = None) -> int:
    return 1
