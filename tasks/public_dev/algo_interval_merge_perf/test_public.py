import time
from solution import merge_and_count_gaps


def test_merge_and_gaps_basic():
    merged, gap = merge_and_count_gaps([(10, 12), (1, 3), (2, 5), (7, 8)])
    assert merged == [(1, 5), (7, 8), (10, 12)]
    assert gap == 4  # (7-5) + (10-8)


def test_large_input_performance():
    intervals = [(i * 3, i * 3 + 1) for i in range(50_000)]
    t0 = time.perf_counter()
    merged, gap = merge_and_count_gaps(intervals)
    elapsed = time.perf_counter() - t0
    assert len(merged) == 50_000
    assert gap == 99_998
    assert elapsed < 0.5
