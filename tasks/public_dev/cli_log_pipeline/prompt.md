# Task: `cli_log_pipeline` (CLI & Streaming Agentic Tooling)

Implement `process_log_stream` and `main` in `solution.py`:
- Log severity order: `{"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}`.
- `process_log_stream(lines: Iterable[str], min_level: str = "INFO", group_by: str = "service") -> dict[str, Any]`:
  - Raise `ValueError` if `min_level` is not a valid level or `group_by` is empty.
  - Skip blank/whitespace-only lines silently.
  - Each non-blank line should be a JSON object containing at least `"level"` (valid severity string) and the `group_by` key (non-empty string). Any malformed JSON, non-dict JSON, unknown level, or missing/empty `group_by` field increments `"malformed_lines"` without crashing.
  - Return:
    ```python
    {
      "total_valid": int,
      "matched": int,
      "malformed_lines": int,
      "counts_by_group": dict[str, int],  # sorted by key
    }
    ```
- `main(argv: list[str] | None = None) -> int`:
  - CLI accepting `--input <path>`, `--min-level <level>` (default `"INFO"`), `--group-by <field>` (default `"service"`).
  - Read UTF-8 lines from `--input`, print `json.dumps(result, sort_keys=True)` to stdout, return `0`.
  - Return `2` (without uncaught traceback) if `--input` file is missing or parameters are invalid.
