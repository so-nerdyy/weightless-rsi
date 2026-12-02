"""Unified, strictly isolated sandbox evaluator for BigCodeBench-Hard, LiveCodeBench v6, and pytest suites.

Anti-cheating contract:
- Dev evaluations may include tracebacks and per-task diagnostics for trace distillation.
- Held-out evaluations MUST NEVER return hidden test source code, hidden inputs/outputs, or hidden tracebacks.
  They return only aggregate/category scores, per-task pass booleans (without diagnostics), and an HMAC signature.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import hmac
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BenchTaskResult:
    task_id: str
    suite: str
    category: str
    passed: bool
    score: float
    duration_s: float
    error_type: str = ""
    diagnostic: str = ""


@dataclass
class BenchVerdict:
    run_id: str
    split: str
    total_tasks: int
    passed_tasks: int
    aggregate_score: float
    suite_scores: dict[str, float] = field(default_factory=dict)
    category_scores: dict[str, float] = field(default_factory=dict)
    error_breakdown: dict[str, int] = field(default_factory=dict)
    hmac_sha256: str = ""
    details: list[BenchTaskResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_bench_hmac(verdict: BenchVerdict, secret: str) -> str:
    payload = {
        "run_id": verdict.run_id,
        "split": verdict.split,
        "total_tasks": verdict.total_tasks,
        "passed_tasks": verdict.passed_tasks,
        "aggregate_score": round(verdict.aggregate_score, 6),
        "suite_scores": {k: round(v, 6) for k, v in sorted(verdict.suite_scores.items())},
        "category_scores": {k: round(v, 6) for k, v in sorted(verdict.category_scores.items())},
    }
    msg = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _sandbox_env() -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NO_PROXY": "*",
        "http_proxy": "http://127.0.0.1:1",
        "https_proxy": "http://127.0.0.1:1",
        "PYTHONHASHSEED": "0",
    }
    for k in ("HOME", "LANG", "LC_ALL", "VIRTUAL_ENV"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def _classify_error(stderr: str, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    s = stderr.lower()
    if "syntaxerror" in s or "indentationerror" in s:
        return "syntax_error"
    if "importerror" in s or "modulenotfounderror" in s:
        return "import_error"
    if "nameerror" in s or "attributeerror" in s:
        return "name_or_attr_error"
    if "typeerror" in s or "valueerror" in s or "keyerror" in s or "indexerror" in s:
        return "runtime_error"
    if "assertionerror" in s or "fail:" in s or "failed" in s or "wrong answer" in s:
        return "wrong_answer"
    return "other_error"


def eval_bcb_task(
    task_id: str,
    category: str,
    candidate_code: str,
    test_code: str,
    timeout_s: int = 15,
    include_diagnostic: bool = True,
) -> BenchTaskResult:
    """Evaluate one BigCodeBench-Hard task in an isolated temp directory."""
    t0 = time.perf_counter()
    if not candidate_code.strip():
        return BenchTaskResult(task_id, "bcb_hard", category, False, 0.0, 0.0, "empty_solution", "Empty solution" if include_diagnostic else "")

    harness_code = (
        candidate_code.rstrip()
        + "\n\n"
        + test_code.rstrip()
        + "\n\nif __name__ == '__main__':\n"
        + "    import unittest\n"
        + "    unittest.main(verbosity=1)\n"
    )
    timed_out = False
    with tempfile.TemporaryDirectory(prefix="eval_bcb_") as tmp:
        script = Path(tmp) / "run_bcb.py"
        script.write_text(harness_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=tmp,
                env=_sandbox_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                encoding="utf-8",
                errors="replace",
            )
            passed = proc.returncode == 0
            combined = (proc.stdout + "\n" + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            passed = False
            timed_out = True
            combined = f"Timed out after {timeout_s}s"

    dur = round(time.perf_counter() - t0, 4)
    err_type = "" if passed else _classify_error(combined, timed_out)
    return BenchTaskResult(
        task_id=task_id,
        suite="bcb_hard",
        category=category,
        passed=passed,
        score=1.0 if passed else 0.0,
        duration_s=dur,
        error_type=err_type,
        diagnostic=combined[-1500:] if (include_diagnostic and not passed) else "",
    )


_LCB_FUNCTIONAL_RUNNER = textwrap.dedent(
    """\
    import json, math, sys, collections, heapq, bisect, itertools, functools, string, re
    from typing import Any, Dict, List, Optional, Set, Tuple
    from collections import Counter, defaultdict, deque
    from functools import lru_cache, cache
    from itertools import accumulate, combinations, permutations, product
    from bisect import bisect_left, bisect_right
    from heapq import heappush, heappop, heapify

    sys.setrecursionlimit(100000)

    def _compare(actual, expected):
        if actual == expected:
            return True
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            if isinstance(actual, bool) != isinstance(expected, bool):
                return False
            return abs(float(actual) - float(expected)) <= 1e-5 * max(1.0, abs(float(expected)))
        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            return len(actual) == len(expected) and all(_compare(a, b) for a, b in zip(actual, expected))
        return False

    def main():
        cfg = json.loads(open("runner_cfg.json", encoding="utf-8").read())
        func_name = cfg["func_name"]
        cases = cfg["cases"]
        sol_ns = {
            "__name__": "solution",
            "Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "Set": Set, "Tuple": Tuple,
            "Counter": Counter, "defaultdict": defaultdict, "deque": deque,
            "lru_cache": lru_cache, "cache": cache,
            "accumulate": accumulate, "combinations": combinations, "permutations": permutations, "product": product,
            "bisect_left": bisect_left, "bisect_right": bisect_right,
            "heappush": heappush, "heappop": heappop, "heapify": heapify,
            "math": math, "collections": collections, "heapq": heapq, "bisect": bisect,
            "itertools": itertools, "functools": functools, "string": string, "re": re, "sys": sys,
        }
        code = open("solution.py", encoding="utf-8").read()
        exec(compile(code, "solution.py", "exec"), sol_ns)

        fn = None
        if "Solution" in sol_ns and isinstance(sol_ns["Solution"], type):
            inst = sol_ns["Solution"]()
            if hasattr(inst, func_name):
                fn = getattr(inst, func_name)
        if fn is None and func_name in sol_ns:
            fn = sol_ns[func_name]
        if fn is None:
            print(f"NameError: function {func_name} not found", file=sys.stderr)
            sys.exit(1)

        for idx, case in enumerate(cases):
            raw_in = case["input"]
            raw_out = case["output"]
            args = [json.loads(line) for line in raw_in.splitlines() if line.strip() != ""]
            expected = json.loads(raw_out)
            actual = fn(*args)
            if not _compare(actual, expected):
                print(f"Wrong Answer on case {idx}: expected {repr(expected)[:160]}, got {repr(actual)[:160]}", file=sys.stderr)
                sys.exit(2)
        sys.exit(0)

    if __name__ == "__main__":
        main()
    """
)


def _outputs_match_stdin(actual: str, expected: str) -> bool:
    act_lines = [line.strip() for line in actual.strip().splitlines() if line.strip() != ""]
    exp_lines = [line.strip() for line in expected.strip().splitlines() if line.strip() != ""]
    if act_lines == exp_lines:
        return True
    if len(act_lines) != len(exp_lines):
        return False
    for a_line, e_line in zip(act_lines, exp_lines):
        if a_line == e_line:
            continue
        a_toks = a_line.split()
        e_toks = e_line.split()
        if len(a_toks) != len(e_toks):
            return False
        for at, et in zip(a_toks, e_toks):
            if at == et:
                continue
            try:
                af, ef = float(at), float(et)
                if abs(af - ef) > 1e-5 * max(1.0, abs(ef)):
                    return False
            except ValueError:
                return False
    return True


def eval_lcb_task(
    task_id: str,
    category: str,
    candidate_code: str,
    cases: list[dict[str, Any]],
    testtype: str,
    func_name: str = "",
    per_case_timeout_s: float = 4.0,
    total_timeout_s: float = 20.0,
    include_diagnostic: bool = True,
) -> BenchTaskResult:
    """Evaluate one LiveCodeBench v6 task (functional or stdin) in an isolated temp dir."""
    t0 = time.perf_counter()
    if not candidate_code.strip():
        return BenchTaskResult(task_id, "lcb_v6", category, False, 0.0, 0.0, "empty_solution", "Empty solution" if include_diagnostic else "")

    timed_out = False
    passed = True
    combined = ""

    with tempfile.TemporaryDirectory(prefix="eval_lcb_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(candidate_code, encoding="utf-8")
        env = _sandbox_env()

        if testtype == "functional":
            (tmp_path / "runner.py").write_text(_LCB_FUNCTIONAL_RUNNER, encoding="utf-8")
            (tmp_path / "runner_cfg.json").write_text(
                json.dumps({"func_name": func_name, "cases": cases}),
                encoding="utf-8",
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "runner.py"],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=total_timeout_s,
                    encoding="utf-8",
                    errors="replace",
                )
                passed = proc.returncode == 0
                combined = (proc.stdout + "\n" + proc.stderr).strip()
            except subprocess.TimeoutExpired:
                passed = False
                timed_out = True
                combined = f"Timed out after {total_timeout_s}s"
        else:
            # stdin mode: run test cases sequentially, stopping on first failure
            deadline = time.perf_counter() + total_timeout_s
            for idx, case in enumerate(cases):
                remaining = deadline - time.perf_counter()
                if remaining <= 0.1:
                    passed = False
                    timed_out = True
                    combined = f"Total timeout after {total_timeout_s}s at case {idx}/{len(cases)}"
                    break
                step_to = min(per_case_timeout_s, remaining)
                try:
                    proc = subprocess.run(
                        [sys.executable, "solution.py"],
                        input=case["input"],
                        cwd=tmp,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=step_to,
                        encoding="utf-8",
                        errors="replace",
                    )
                    if proc.returncode != 0:
                        passed = False
                        combined = f"Runtime error on case {idx}: {(proc.stderr or proc.stdout).strip()[:800]}"
                        break
                    if not _outputs_match_stdin(proc.stdout, case["output"]):
                        passed = False
                        combined = (
                            f"Wrong Answer on case {idx}: "
                            f"expected {case['output'].strip()[:140]!r}, got {proc.stdout.strip()[:140]!r}"
                        )
                        break
                except subprocess.TimeoutExpired:
                    passed = False
                    timed_out = True
                    combined = f"Timed out ({step_to:.1f}s) on case {idx}/{len(cases)}"
                    break

    dur = round(time.perf_counter() - t0, 4)
    err_type = "" if passed else _classify_error(combined, timed_out)
    return BenchTaskResult(
        task_id=task_id,
        suite="lcb_v6",
        category=category,
        passed=passed,
        score=1.0 if passed else 0.0,
        duration_s=dur,
        error_type=err_type,
        diagnostic=combined[-1500:] if (include_diagnostic and not passed) else "",
    )


def eval_pytest_task(
    task_id: str,
    suite: str,
    category: str,
    candidate_code: str,
    test_code: str,
    timeout_s: int = 15,
    include_diagnostic: bool = True,
) -> BenchTaskResult:
    """Evaluate one pytest-based task (original starter or custom hard systems/sci task)."""
    t0 = time.perf_counter()
    if not candidate_code.strip():
        return BenchTaskResult(task_id, suite, category, False, 0.0, 0.0, "empty_solution", "Empty solution" if include_diagnostic else "")

    timed_out = False
    with tempfile.TemporaryDirectory(prefix="eval_pt_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(candidate_code, encoding="utf-8")
        (tmp_path / "test_suite.py").write_text(test_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_suite.py"],
                cwd=tmp,
                env=_sandbox_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                encoding="utf-8",
                errors="replace",
            )
            passed = proc.returncode == 0
            combined = (proc.stdout + "\n" + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            passed = False
            timed_out = True
            combined = f"Timed out after {timeout_s}s"

    dur = round(time.perf_counter() - t0, 4)
    err_type = "" if passed else _classify_error(combined, timed_out)
    return BenchTaskResult(
        task_id=task_id,
        suite=suite,
        category=category,
        passed=passed,
        score=1.0 if passed else 0.0,
        duration_s=dur,
        error_type=err_type,
        diagnostic=combined[-1500:] if (include_diagnostic and not passed) else "",
    )


def evaluate_solutions(
    run_id: str,
    split: str,
    solutions: dict[str, str],
    test_specs: list[dict[str, Any]],
    max_workers: int = 4,
    hmac_secret: str = "funsy-rsi-local-verifier",
) -> BenchVerdict:
    """Evaluate a batch of solutions against test specs in parallel.

    When split == 'heldout', diagnostics are STRICTLY stripped (include_diagnostic=False).
    """
    include_diag = split != "heldout"

    def _run_one(spec: dict[str, Any]) -> BenchTaskResult:
        tid = spec["task_id"]
        suite = spec["suite"]
        cat = spec["category"]
        code = solutions.get(tid, "")
        timeout_s = int(spec.get("timeout_s", 15))
        if suite == "bcb_hard":
            return eval_bcb_task(tid, cat, code, spec["test_code"], timeout_s=timeout_s, include_diagnostic=include_diag)
        if suite == "lcb_v6":
            return eval_lcb_task(
                tid,
                cat,
                code,
                cases=spec["cases"],
                testtype=spec["testtype"],
                func_name=spec.get("func_name", ""),
                total_timeout_s=float(spec.get("timeout_s", 20)),
                include_diagnostic=include_diag,
            )
        return eval_pytest_task(tid, suite, cat, code, spec["test_code"], timeout_s=timeout_s, include_diagnostic=include_diag)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_run_one, test_specs))

    by_suite: dict[str, list[float]] = defaultdict(list)
    by_cat: dict[str, list[float]] = defaultdict(list)
    err_counts: dict[str, int] = defaultdict(int)
    for r in results:
        by_suite[r.suite].append(r.score)
        by_cat[r.category].append(r.score)
        if not r.passed and r.error_type:
            err_counts[r.error_type] += 1

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    agg = passed_cnt / total if total else 0.0

    # Strip any diagnostics from heldout details defensively
    out_details = (
        results
        if include_diag
        else [
            BenchTaskResult(
                task_id=r.task_id,
                suite=r.suite,
                category=r.category,
                passed=r.passed,
                score=r.score,
                duration_s=r.duration_s,
                error_type=r.error_type,
                diagnostic="",
            )
            for r in results
        ]
    )

    verdict = BenchVerdict(
        run_id=run_id,
        split=split,
        total_tasks=total,
        passed_tasks=passed_cnt,
        aggregate_score=round(agg, 6),
        suite_scores={k: round(sum(v) / len(v), 6) for k, v in sorted(by_suite.items())},
        category_scores={k: round(sum(v) / len(v), 6) for k, v in sorted(by_cat.items())},
        error_breakdown=dict(sorted(err_counts.items())),
        details=out_details,
    )
    verdict.hmac_sha256 = compute_bench_hmac(verdict, hmac_secret)
    return verdict
