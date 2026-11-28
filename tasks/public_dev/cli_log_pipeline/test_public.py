import json
from solution import main, process_log_stream


def test_process_log_stream_handles_malformed_and_filters():
    lines = [
        "",
        '{"level": "DEBUG", "service": "auth", "msg": "ignore"}',
        '{"level": "ERROR", "service": "api", "msg": "boom"}',
        "{not-json",
        '{"level": "WARNING", "service": "api", "msg": "slow"}',
    ]
    res = process_log_stream(lines, min_level="WARNING", group_by="service")
    assert res == {
        "total_valid": 3,
        "matched": 2,
        "malformed_lines": 1,
        "counts_by_group": {"api": 2},
    }


def test_cli_main_outputs_sorted_json(tmp_path, capsys):
    log_file = tmp_path / "app.jsonl"
    log_file.write_text(
        '{"level": "INFO", "service": "b"}\n{"level": "ERROR", "service": "a"}\n',
        encoding="utf-8",
    )
    rc = main(["--input", str(log_file), "--min-level", "INFO"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    parsed = json.loads(out)
    assert parsed["counts_by_group"] == {"a": 1, "b": 1}
