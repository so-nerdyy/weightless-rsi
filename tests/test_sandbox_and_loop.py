import json
import shutil
import subprocess
from pathlib import Path

from core.loop import load_tree_nodes, run_loop
from core.modal_client import LocalSandboxVerifier
from core.schemas import EvalRequest
from modal_verifier.sandbox_runner import verify_verdict_hmac


REPO_ROOT = Path(__file__).resolve().parent.parent


REFERENCE_SOLUTIONS = {
    "py_lru_ttl_bugfix": '''
from __future__ import annotations
import time
from collections import OrderedDict
from typing import Any, Callable

class TTLCache:
    def __init__(self, capacity: int, ttl_seconds: float, clock: Callable[[], float] | None = None) -> None:
        if capacity <= 0 or ttl_seconds <= 0:
            raise ValueError("capacity and ttl_seconds must be positive")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self.clock = clock or time.monotonic
        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def _purge_expired(self) -> None:
        now = self.clock()
        expired = [k for k, (_, exp) in self._data.items() if now >= exp]
        for k in expired:
            del self._data[k]

    def get(self, key: str) -> Any | None:
        self._purge_expired()
        if key not in self._data:
            return None
        val, exp = self._data[key]
        self._data.move_to_end(key)
        return val

    def put(self, key: str, value: Any) -> None:
        self._purge_expired()
        exp = self.clock() + self.ttl_seconds
        if key in self._data:
            self._data[key] = (value, exp)
            self._data.move_to_end(key)
            return
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        self._data[key] = (value, exp)

    def size(self) -> int:
        self._purge_expired()
        return len(self._data)
''',
    "cli_log_pipeline": '''
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Iterable

LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}

def process_log_stream(lines: Iterable[str], min_level: str = "INFO", group_by: str = "service") -> dict[str, Any]:
    if min_level not in LEVELS:
        raise ValueError(f"Invalid min_level: {min_level}")
    if not group_by:
        raise ValueError("group_by must be non-empty")
    threshold = LEVELS[min_level]
    total_valid = 0
    matched = 0
    malformed = 0
    counts: dict[str, int] = {}
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(obj, dict):
            malformed += 1
            continue
        lvl = obj.get("level")
        grp = obj.get(group_by)
        if not isinstance(lvl, str) or lvl not in LEVELS or not isinstance(grp, str) or not grp:
            malformed += 1
            continue
        total_valid += 1
        if LEVELS[lvl] >= threshold:
            matched += 1
            counts[grp] = counts.get(grp, 0) + 1
    return {
        "total_valid": total_valid,
        "matched": matched,
        "malformed_lines": malformed,
        "counts_by_group": dict(sorted(counts.items())),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--min-level", default="INFO")
    parser.add_argument("--group-by", default="service")
    try:
        args = parser.parse_args(argv)
        path = Path(args.input)
        if not path.is_file():
            return 2
        lines = path.read_text(encoding="utf-8").splitlines()
        res = process_log_stream(lines, min_level=args.min_level, group_by=args.group_by)
        print(json.dumps(res, sort_keys=True))
        return 0
    except (ValueError, SystemExit):
        return 2
''',
    "algo_interval_merge_perf": '''
from __future__ import annotations

def merge_and_count_gaps(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    for s, e in intervals:
        if s > e:
            raise ValueError(f"Invalid interval: {(s, e)}")
    if not intervals:
        return [], 0
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ls, le = merged[-1]
        if s <= le:
            if e > le:
                merged[-1] = (ls, e)
        else:
            merged.append((s, e))
    total_gap = sum(merged[i][0] - merged[i - 1][1] for i in range(1, len(merged)))
    return merged, total_gap
''',
    "spec_cron_validator": '''
from __future__ import annotations
from datetime import datetime

BOUNDS = [
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day_of_month", 1, 31),
    ("month", 1, 12),
    ("day_of_week", 0, 6),
]

def _parse_field(token: str, lo: int, hi: int) -> set[int]:
    if not token:
        raise ValueError("Empty field")
    out: set[int] = set()
    for part in token.split(","):
        if not part:
            raise ValueError(f"Empty list item in {token}")
        if "/" in part:
            pieces = part.split("/")
            if len(pieces) != 2 or not pieces[1].isdigit():
                raise ValueError(f"Invalid step in {part}")
            step = int(pieces[1])
            if step <= 0:
                raise ValueError("Step must be positive")
            base = pieces[0]
        else:
            step = 1
            base = part
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            bounds = base.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(f"Invalid range {base}")
            start, end = int(bounds[0]), int(bounds[1])
            if start > end or start < lo or end > hi:
                raise ValueError(f"Range out of bounds: {base}")
        else:
            if not base.isdigit():
                raise ValueError(f"Non-integer token: {base}")
            val = int(base)
            if val < lo or val > hi:
                raise ValueError(f"Value out of bounds: {val}")
            if step != 1:
                raise ValueError("Step requires wildcard or range")
            start, end = val, val
        out.update(range(start, end + 1, step))
    return out

def validate_cron(expr: str) -> dict[str, set[int]]:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("Cron expression must have 5 fields")
    return {name: _parse_field(tok, lo, hi) for (name, lo, hi), tok in zip(BOUNDS, parts)}

def matches_cron(expr: str, dt: datetime) -> bool:
    parsed = validate_cron(expr)
    dow = (dt.weekday() + 1) % 7
    return (
        dt.minute in parsed["minute"]
        and dt.hour in parsed["hour"]
        and dt.day in parsed["day_of_month"]
        and dt.month in parsed["month"]
        and dow in parsed["day_of_week"]
    )
''',
}


def test_starters_fail_and_references_pass_with_hmac_and_isolation():
    verifier = LocalSandboxVerifier(
        dev_dir=REPO_ROOT / "tasks" / "public_dev",
        heldout_dir=REPO_ROOT / "private_hidden_template",
        hmac_secret="test-secret",
    )

    starter_solutions = {
        tid: (REPO_ROOT / "tasks" / "public_dev" / tid / "starter.py").read_text(encoding="utf-8")
        for tid in REFERENCE_SOLUTIONS
    }
    starter_dev = verifier.eval_dev(EvalRequest(node_id="base", git_sha="000", solutions=starter_solutions))
    assert starter_dev.aggregate_score < 1.0
    assert len(starter_dev.details) == 4

    ref_dev = verifier.eval_dev(
        EvalRequest(
            node_id="ref",
            git_sha="111",
            solutions=REFERENCE_SOLUTIONS,
            parent_category_scores=starter_dev.category_scores,
            parent_aggregate_score=starter_dev.aggregate_score,
        )
    )
    assert ref_dev.aggregate_score == 1.0
    assert ref_dev.promotion_allowed is True
    assert verify_verdict_hmac(ref_dev, "test-secret") is True

    ref_heldout = verifier.grade_heldout(
        EvalRequest(
            node_id="ref",
            git_sha="111",
            solutions=REFERENCE_SOLUTIONS,
            parent_category_scores=starter_dev.category_scores,
            parent_aggregate_score=starter_dev.aggregate_score,
        )
    )
    assert ref_heldout.aggregate_score == 1.0
    assert ref_heldout.promotion_allowed is True
    assert ref_heldout.details == []  # Never leak hidden test details
    assert verify_verdict_hmac(ref_heldout, "test-secret") is True


def test_category_regression_blocks_promotion():
    verifier = LocalSandboxVerifier(
        dev_dir=REPO_ROOT / "tasks" / "public_dev",
        heldout_dir=REPO_ROOT / "private_hidden_template",
    )
    broken = dict(REFERENCE_SOLUTIONS)
    broken["cli_log_pipeline"] = "def process_log_stream(*a, **k): return {}\ndef main(argv=None): return 1\n"

    verdict = verifier.grade_heldout(
        EvalRequest(
            node_id="cand",
            git_sha="222",
            solutions=broken,
            parent_category_scores={"tool_cli_agentic": 1.0, "algo_perf": 0.0},
            parent_aggregate_score=0.5,
        )
    )
    assert verdict.regression_detected is True
    assert verdict.promotion_allowed is False


class DeterministicMockLLM:
    """Mock LLM simulating 1 bad edit (iter 1) followed by 1 valid harness edit (iter 2)."""

    def __init__(self) -> None:
        self.evolver_calls = 0

    def complete(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> str:
        # Evolver call detection
        if "AHE Harness Evolver" in system_prompt:
            self.evolver_calls += 1
            if self.evolver_calls == 1:
                # Iter 1: propose a regressing planner edit that breaks all tasks
                bad_planner = '''
def solve_task(task_id, task_prompt, starter_code, system_prompt, active_skills, llm_client):
    return "def broken_stub(): pass\\n"
'''
                return json.dumps(
                    {
                        "root_cause_tag": "bad_stub_attempt",
                        "edits": [
                            {
                                "file_path": "harness/planner.py",
                                "intent": "Test regressing edit",
                                "falsifiable_prediction": "Should fix py_lru_ttl_bugfix",
                                "target_tasks": ["py_lru_ttl_bugfix"],
                                "new_content": bad_planner,
                            }
                        ],
                    }
                )

            # Iter 2: valid harness improvement injecting a hint tag recognized by mock solver
            improved_planner = '''
from harness.tool_wrappers import check_syntax, extract_python_code, format_skill_context

def solve_task(task_id, task_prompt, starter_code, system_prompt, active_skills, llm_client):
    skill_block = format_skill_context(active_skills)
    raw = llm_client.complete(system_prompt=system_prompt, user_prompt=f"[SOLVE_V2]\\n## Task: {task_id}\\n{skill_block}")
    code = extract_python_code(raw, fallback=starter_code)
    ok, _ = check_syntax(code)
    return code if ok else starter_code
'''
            return json.dumps(
                {
                    "root_cause_tag": "enable_solve_v2_context",
                    "edits": [
                        {
                            "file_path": "harness/planner.py",
                            "intent": "Add SOLVE_V2 structured prompt wrapper",
                            "falsifiable_prediction": "Fixes all 4 tasks",
                            "target_tasks": list(REFERENCE_SOLUTIONS.keys()),
                            "new_content": improved_planner,
                        }
                    ],
                }
            )

        # Task-solver calls
        for tid, ref_code in REFERENCE_SOLUTIONS.items():
            if f"Task: {tid}" in user_prompt:
                if "[SOLVE_V2]" in user_prompt:
                    return f"```python\n{ref_code}\n```"
                # Baseline H_0 only solves 1 of 4 tasks cleanly; others fall back to starter
                if tid == "py_lru_ttl_bugfix":
                    return f"```python\n{ref_code}\n```"
                return "```python\n# incomplete\n```"
        return ""


def test_end_to_end_closed_loop_rollback_and_promotion(tmp_path: Path):
    for folder in ("config", "harness", "skills", "tasks", "private_hidden_template", "ledger"):
        shutil.copytree(REPO_ROOT / folder, tmp_path / folder)

    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "rsi-test"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.email", "rsi-test@example.com"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "seed"], cwd=str(tmp_path), check=True, capture_output=True)

    verifier = LocalSandboxVerifier(
        dev_dir=tmp_path / "tasks" / "public_dev",
        heldout_dir=tmp_path / "private_hidden_template",
    )
    mock_llm = DeterministicMockLLM()

    results = run_loop(repo_root=tmp_path, iterations=2, verifier=verifier, llm_client=mock_llm)
    assert len(results) == 2
    assert results[0].status == "rejected"
    assert results[1].status == "promoted"
    assert results[1].dev_score == 1.0
    assert results[1].heldout_score == 1.0

    tree = load_tree_nodes(tmp_path / "ledger" / "tree.jsonl")
    assert [n.node_id for n in tree] == ["node_0000", "node_0001", "node_0002"]
    assert tree[0].heldout_score < tree[2].heldout_score

    rejection_lines = (tmp_path / "ledger" / "rejection_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rejection_lines) == 1
