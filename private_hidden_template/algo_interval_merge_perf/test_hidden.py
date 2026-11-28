import pytest
from solution import merge_and_count_gaps


def test_empty_and_single():
    assert merge_and_count_gaps([]) == ([], 0)
    assert merge_and_count_gaps([(5, 5)]) == ([(5, 5)], 0)


def test_invalid_interval_raises():
    with pytest.raises(ValueError):
        merge_and_count_gaps([(5, 2)])


def test_touching_and_negative_intervals():
    merged, gap = merge_and_count_gaps([(-10, -5), (-5, -1), (2, 4), (3, 6)])
    assert merged == [(-10, -1), (2, 6)]
    assert gap == 3
