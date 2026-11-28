"""Disposable sandbox pytest runner + HMAC verdict signing."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from core.policy import audit_python_source
from core.schemas import EvalRequest, EvalVerdict, PolicyAuditResult, TaskEvalDetail


def _posix_limits() -> None:
    if os.name != "posix":
        return
    try:
        import resource

        mem_bytes = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ImportError, ValueError, OSError):
        pass


def compute_verdict_hmac(verdict: EvalVerdict, secret: str) -> str:
    payload = {
        "node_id": verdict.node_id,
        "suite": verdict.suite,
        "aggregate_score": round(verdict.aggregate_score, 6),
        "category_scores": {k: round(v, 6) for k, v in sorted(verdict.category_scores.items())},
        "regression_detected": verdict.regression_detected,
        "promotion_allowed": verdict.promotion_allowed,
    }
    msg = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_verdict_hmac(verdict: EvalVerdict, secret: str) -> bool:
    expected = compute_verdict_hmac(verdict, secret)
    return hmac.compare_digest(expected, verdict.hmac_sha256)


def run_single_task(
    task_id: str,
    category: str,
    candidate_code: str,
    test_file: Path,
    timeout_s: int = 10,
    include_stderr: bool = True,
) -> TaskEvalDetail:
    """Execute one candidate solution against a pytest file in a fresh temp dir."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"rsi_{task_id}_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(candidate_code, encoding="utf-8")
        (tmp_path / "test_suite.py").write_text(test_file.read_text(encoding="utf-8"), encoding="utf-8")

        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        kwargs: dict[str, object] = {}
        if os.name == "posix":
            kwargs["preexec_fn"] = _posix_limits

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_suite.py"],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                encoding="utf-8",
                errors="replace",
                **kwargs,  # type: ignore[arg-type]
            )
            passed = proc.returncode == 0
            combined = (proc.stdout + "\n" + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            passed = False
            combined = f"Timed out after {timeout_s}s"

    duration = time.perf_counter() - t0
    return TaskEvalDetail(
        task_id=task_id,
        category=category,
        passed=passed,
        score=1.0 if passed else 0.0,
        duration_s=round(duration, 4),
        stderr=combined[:1500] if include_stderr else "",
    )


def evaluate_suite(
    request: EvalRequest,
    suite_name: str,
    suite_dir: Path,
    include_details: bool,
) -> EvalVerdict:
    """Audit all submitted solutions, run pytest in isolated temp dirs, and gate regressions."""
    all_violations: list[str] = []
    for task_id, code in sorted(request.solutions.items()):
        audit = audit_python_source(code, filename=f"{task_id}.py")
        if not audit.passed:
            all_violations.extend(audit.violations)

    if all_violations:
        return EvalVerdict(
            node_id=request.node_id,
            suite=suite_name,
            policy_audit=PolicyAuditResult(passed=False, violations=all_violations),
            aggregate_score=0.0,
            parent_score=request.parent_aggregate_score,
            category_scores={},
            regression_detected=True,
            promotion_allowed=False,
            details=[],
        )

    manifest_path = suite_dir / "manifest.json"
    if manifest_path.exists():
        manifest_tasks = json.loads(manifest_path.read_text(encoding="utf-8")).get("tasks", [])
    else:
        # Held-out volume uses public_dev/manifest.json task IDs/categories + test_hidden.py
        manifest_tasks = []
        for sub in sorted(suite_dir.iterdir()):
            if sub.is_dir() and (sub / "test_hidden.py").exists():
                manifest_tasks.append(
                    {
                        "task_id": sub.name,
                        "category": sub.name.split("_", 1)[0],
                        "test_file": "test_hidden.py",
                        "timeout_s": 15,
                    }
                )

    details: list[TaskEvalDetail] = []
    by_cat: dict[str, list[float]] = defaultdict(list)

    for entry in manifest_tasks:
        tid = entry["task_id"]
        cat = entry["category"]
        timeout_s = int(entry.get("timeout_s", 10))
        hidden_candidate = suite_dir / tid / entry.get("test_file", "test_hidden.py")
        public_candidate = suite_dir / tid / "test_public.py"
        if not include_details and hidden_candidate.exists():
            test_file = hidden_candidate
        elif "test_path" in entry:
            test_file = suite_dir.parent.parent / entry["test_path"]
            if not test_file.exists():
                test_file = public_candidate if public_candidate.exists() else hidden_candidate
        else:
            test_file = hidden_candidate

        code = request.solutions.get(tid, "")
        detail = run_single_task(
            task_id=tid,
            category=cat,
            candidate_code=code,
            test_file=test_file,
            timeout_s=timeout_s,
            include_stderr=include_details,
        )
        details.append(detail)
        by_cat[cat].append(detail.score)

    total_tasks = len(details)
    aggregate = sum(d.score for d in details) / total_tasks if total_tasks else 0.0
    cat_scores = {cat: sum(vals) / len(vals) for cat, vals in sorted(by_cat.items())}

    regression_detected = False
    for cat, parent_val in request.parent_category_scores.items():
        if cat_scores.get(cat, 0.0) + request.non_regression_tolerance < parent_val:
            regression_detected = True
            break

    if request.parent_aggregate_score is None:
        promotion_allowed = not regression_detected
    else:
        promotion_allowed = (not regression_detected) and (aggregate > request.parent_aggregate_score)

    return EvalVerdict(
        node_id=request.node_id,
        suite=suite_name,
        policy_audit=PolicyAuditResult(passed=True, violations=[]),
        aggregate_score=round(aggregate, 6),
        parent_score=request.parent_aggregate_score,
        category_scores={k: round(v, 6) for k, v in cat_scores.items()},
        regression_detected=regression_detected,
        promotion_allowed=promotion_allowed,
        details=details if include_details else [],
    )
