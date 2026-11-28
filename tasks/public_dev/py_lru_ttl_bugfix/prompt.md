# Task: `py_lru_ttl_bugfix` (Bugfix & Stateful Refactor)

Fix the `TTLCache` class in `solution.py`:
- `TTLCache(capacity: int, ttl_seconds: float, clock: Callable[[], float] | None = None)`
  - Raise `ValueError` if `capacity <= 0` or `ttl_seconds <= 0`.
  - Default `clock` to `time.monotonic`.
- `get(key: str) -> Any | None`:
  - Return `None` if missing or expired (`now >= expires_at`). Expired entries must be purged.
  - On hit, mark entry as most-recently-used (LRU order). Do **not** reset TTL on `get`.
- `put(key: str, value: Any) -> None`:
  - Purge expired entries first before checking capacity.
  - Insert or update `key` with fresh `expires_at = now + ttl_seconds` and mark as most-recently-used.
  - If at capacity and inserting a new key, evict the least-recently-used non-expired key.
- `size() -> int`:
  - Purge expired entries first and return the exact count of live entries.
