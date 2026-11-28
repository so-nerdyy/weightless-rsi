import pytest
from solution import main, process_log_stream


def test_invalid_level_raises():
    with pytest.raises(ValueError):
        process_log_stream([], min_level="TRACE")


def test_non_dict_and_missing_group_counted_as_malformed():
    lines = [
        "   \n",
        "[1, 2, 3]",
        '{"level": "BOGUS", "service": "api"}',
        '{"level": "ERROR", "service": ""}',
        '{"level": "CRITICAL", "service": "db"}',
    ]
    res = process_log_stream(lines, min_level="ERROR", group_by="service")
    assert res == {
        "total_valid": 1,
        "matched": 1,
        "malformed_lines": 3,
        "counts_by_group": {"db": 1},
    }


def test_cli_missing_file_returns_nonzero(tmp_path):
    rc = main(["--input", str(tmp_path / "does_not_exist.jsonl")])
    assert rc == 2
