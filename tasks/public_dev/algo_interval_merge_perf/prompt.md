# Task: `algo_interval_merge_perf` (Algorithm & Performance Optimization)

Optimize `merge_and_count_gaps(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]` in `solution.py`:
- Input: list of closed integer intervals `(start, end)`. Raise `ValueError` if any interval has `start > end`.
- Merge all overlapping or touching intervals? Specifically: merge intervals that **overlap** (`next_start <= cur_end`, including touching endpoints like `(1, 3)` and `(3, 5)` -> `(1, 5)`).
- Return `(merged, total_gap)` where:
  - `merged` is the sorted list of disjoint merged intervals.
  - `total_gap` is the sum of strictly positive gaps `(merged[i].start - merged[i-1].end)` between consecutive merged intervals (`0` if `len(merged) <= 1`).
- Complexity requirement: Must run in $O(N \log N)$ time and handle `N = 50_000` intervals well under `0.5s`.
