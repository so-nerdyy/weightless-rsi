# Task: `spec_cron_validator` (Spec-Driven Verification & Parsing)

Implement a strict 5-field cron validator & matcher in `solution.py`:
- Fields (space-separated, exactly 5 fields):
  1. `minute`: `0..59`
  2. `hour`: `0..23`
  3. `day_of_month`: `1..31`
  4. `month`: `1..12`
  5. `day_of_week`: `0..6` (0 = Sunday .. 6 = Saturday)
- Supported syntax per field (comma-separated items):
  - `*` or `*/step`
  - `N` (exact integer)
  - `A-B` (inclusive range, requiring `A <= B`)
  - `A-B/step` (stepped inclusive range, requiring `A <= B` and `step >= 1`)
  - Reject leading/trailing/empty list items, `step <= 0`, out-of-bounds numbers, or non-integer tokens by raising `ValueError`.
- `validate_cron(expr: str) -> dict[str, set[int]]`:
  - Returns `{"minute": ..., "hour": ..., "day_of_month": ..., "month": ..., "day_of_week": ...}` or raises `ValueError`.
- `matches_cron(expr: str, dt: datetime) -> bool`:
  - Note: Python's `datetime.weekday()` has Monday=0..Sunday=6; convert to cron `day_of_week` where Sunday=0, Monday=1, ..., Saturday=6 (`(dt.weekday() + 1) % 7`).
  - Returns `True` iff all 5 fields match `dt`.
