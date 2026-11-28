from datetime import datetime
import pytest
from solution import matches_cron, validate_cron


@pytest.mark.parametrize(
    "bad_expr",
    [
        "* * * *",
        "* * * * * *",
        "*/0 * * * *",
        "10-5 * * * *",
        "1,,2 * * * *",
        "* 24 * * *",
        "* * * 13 *",
        "* * * * 7",
        "abc * * * *",
    ],
)
def test_strict_rejection(bad_expr):
    with pytest.raises(ValueError):
        validate_cron(bad_expr)


def test_stepped_range_and_saturday():
    parsed = validate_cron("5-20/5 0-4/2 31 12 6")
    assert parsed["minute"] == {5, 10, 15, 20}
    assert parsed["hour"] == {0, 2, 4}
    # 2026-12-26 is Saturday (cron dow 6); 2026-12-31 is Thursday (cron dow 4)
    assert matches_cron("0 0 31 12 4", datetime(2026, 12, 31, 0, 0)) is True
    assert matches_cron("0 0 31 12 6", datetime(2026, 12, 31, 0, 0)) is False
