from datetime import datetime
import pytest
from solution import matches_cron, validate_cron


def test_validate_cron_ranges_and_steps():
    parsed = validate_cron("*/15 9-17 1,15 * 1-5")
    assert parsed["minute"] == {0, 15, 30, 45}
    assert parsed["hour"] == set(range(9, 18))
    assert parsed["day_of_month"] == {1, 15}
    assert parsed["month"] == set(range(1, 13))
    assert parsed["day_of_week"] == {1, 2, 3, 4, 5}


def test_matches_cron_weekday_mapping():
    # 2026-11-29 is a Sunday -> cron dow 0
    sun = datetime(2026, 11, 29, 10, 30)
    assert matches_cron("30 10 * * 0", sun) is True
    assert matches_cron("30 10 * * 1", sun) is False


def test_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        validate_cron("60 * * * *")
    with pytest.raises(ValueError):
        validate_cron("* * 0 * *")
