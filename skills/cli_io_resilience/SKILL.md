# Skill: CLI & Streaming I/O Resilience

When building CLI pipelines and line-oriented parsers:
1. Ignore blank/whitespace-only lines gracefully instead of treating them as errors.
2. Catch `json.JSONDecodeError` (and missing required keys) per line, incrementing `malformed_lines` without aborting the stream.
3. Produce deterministic JSON output (`sort_keys=True`) and return clean non-zero exit codes on invalid CLI flags.
