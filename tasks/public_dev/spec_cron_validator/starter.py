"""Starter incomplete cron validator."""

from __future__ import annotations

from datetime import datetime


def validate_cron(expr: str) -> dict[str, set[int]]:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError("Expected 5 fields")
    return {
        "minute": {0},
        "hour": {0},
        "day_of_month": {1},
        "month": {1},
        "day_of_week": {0},
    }


def matches_cron(expr: str, dt: datetime) -> bool:
    parsed = validate_cron(expr)
    return dt.minute in parsed["minute"] and dt.hour in parsed["hour"]
