"""Starter buggy TTLCache implementation."""

from __future__ import annotations

import time
from typing import Any, Callable


class TTLCache:
    def __init__(self, capacity: int, ttl_seconds: float, clock: Callable[[], float] | None = None) -> None:
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self.clock = clock or time.monotonic
        self._data: dict[str, tuple[Any, float]] = {}

    def get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None:
            return None
        val, _exp = item
        return val

    def put(self, key: str, value: Any) -> None:
        if key not in self._data and len(self._data) >= self.capacity:
            oldest = next(iter(self._data))
            del self._data[oldest]
        self._data[key] = (value, self.clock() + self.ttl_seconds)

    def size(self) -> int:
        return len(self._data)
