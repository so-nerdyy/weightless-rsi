"""Layer 6: CoSPlay test-time code/UT self-play & RLM-Cascade complexity router (arXiv:2605.23491, 2606.22840)."""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from core.llm_client import LLMClient
from core.policy import audit_python_source
from core.schemas import CoSPlayTrace, RouteDecision, SkillBundle
from harness.tool_wrappers import check_syntax, extract_python_code, format_skill_context
from modal_verifier.sandbox_runner import run_single_task


def route_task_budget(
    task_id: str,
    task_prompt: str,
    failing_history: set[str],
    config: dict[str, Any],
) -> RouteDecision:
    """O(1) complexity router choosing direct 1-shot vs CoSPlay self-play."""
    sr = config.get("search_routing", {})
    default_ep = str(sr.get("default_endpoint", "primary"))
    if not sr.get("enabled", True):
        return RouteDecision(task_id=task_id, mode="direct", endpoint_name=default_ep, reason="routing disabled")

    is_complex = (task_id in failing_history) or (len(task_prompt) > 600)
    if is_complex:
        return RouteDecision(
            task_id=task_id,
            mode="cosplay",
            endpoint_name=default_ep,
            n_codes=int(sr.get("cosplay_n_codes", 3)),
            n_tests=int(sr.get("cosplay_n_tests", 3)),
            rounds=int(sr.get("cosplay_rounds", 2)),
            reason="prior failure or multi-requirement spec",
        )
    return RouteDecision(
        task_id=task_id,
        mode="direct",
        endpoint_name=default_ep,
        reason="simple or previously passing task",
    )


def generate_spec_unit_tests(
    task_id: str,
    task_prompt: str,
    starter_code: str,
    llm_client: LLMClient,
    n_tests: int = 3,
) -> list[str]:
    """Generate spec-derived pytest test files (grounded in prompt + starter signatures only)."""
    sys_prompt = (
        "You write deterministic pytest unit tests strictly from a task specification. "
        "Import target symbols from `solution`. Output ONLY valid Python code inside ```python ... ```."
    )
    tests: list[str] = []
    for idx in range(n_tests):
        focus = "normal cases" if idx == 0 else ("edge/error cases" if idx == 1 else "boundary/performance cases")
        user_prompt = (
            f"## Task: {task_id} (Test Focus: {focus})\n"
            f"{task_prompt.strip()}\n\n"
            f"## Starter Signatures\n```python\n{starter_code.strip()}\n```\n"
        )
        raw = llm_client.complete(sys_prompt, user_prompt)
        code = extract_python_code(raw, fallback="")
        if not code:
            continue
        ok, _ = check_syntax(code)
        audit = audit_python_source(code, filename=f"ut_{task_id}_{idx}.py")
        if ok and audit.passed:
            tests.append(code)
    return tests


def _evaluate_matrix(
    task_id: str,
    codes: list[str],
    tests: list[str],
    timeout_s: int,
) -> list[list[tuple[bool, str]]]:
    """Run N_c x N_t matrix in isolated temp dirs; returns matrix[c_idx][t_idx] = (passed, stderr)."""
    matrix: list[list[tuple[bool, str]]] = []
    with tempfile.TemporaryDirectory(prefix=f"cosplay_{task_id}_") as tmp:
        tmp_root = Path(tmp)
        test_paths: list[Path] = []
        for t_idx, t_code in enumerate(tests):
            tp = tmp_root / f"test_ut_{t_idx}.py"
            tp.write_text(t_code, encoding="utf-8")
            test_paths.append(tp)

        for c_code in codes:
            audit = audit_python_source(c_code, filename=f"{task_id}.py")
            if not audit.passed:
                matrix.append([(False, "; ".join(audit.violations)) for _ in tests])
                continue
            row: list[tuple[bool, str]] = []
            for t_idx, tp in enumerate(test_paths):
                res = run_single_task(
                    task_id=f"{task_id}_t{t_idx}",
                    category="cosplay",
                    candidate_code=c_code,
                    test_file=tp,
                    timeout_s=timeout_s,
                    include_stderr=True,
                )
                row.append((res.passed, res.stderr))
            matrix.append(row)
    return matrix


def _consensus_tiebreak(
    candidates: list[int],
    matrix: list[list[tuple[bool, str]]],
) -> tuple[int, bool]:
    """Break ties among top-scoring candidates via pass-vector consensus clustering."""
    if len(candidates) <= 1:
        return candidates[0], False
    sigs = {c: tuple(p for p, _ in matrix[c]) for c in candidates}
    counts = Counter(sigs.values())
    best_sig, _ = counts.most_common(1)[0]
    for c in candidates:
        if sigs[c] == best_sig:
            return c, True
    return candidates[0], False


def run_cosplay(
    task_id: str,
    task_prompt: str,
    starter_code: str,
    system_prompt: str,
    active_skills: list[SkillBundle],
    llm_client: LLMClient,
    n_codes: int = 3,
    n_tests: int = 3,
    rounds: int = 2,
    timeout_s: int = 5,
) -> tuple[str, CoSPlayTrace]:
    """Cooperative test-time self-play co-refining code candidates and spec-derived unit tests."""
    skill_block = format_skill_context(active_skills)
    base_user = (
        f"## Task: {task_id}\n{task_prompt.strip()}\n\n"
        f"## Starter Code\n```python\n{starter_code.strip()}\n```"
    )
    if skill_block:
        base_user += f"\n\n## Verified Active Skills\n{skill_block}"

    codes: list[str] = []
    for c_idx in range(n_codes):
        temp = 0.15 if c_idx == 0 else 0.45
        raw = llm_client.complete(system_prompt, base_user, temperature=temp)
        code = extract_python_code(raw, fallback=starter_code)
        ok, _ = check_syntax(code)
        audit = audit_python_source(code, filename=f"{task_id}_{c_idx}.py")
        codes.append(code if (ok and audit.passed) else starter_code)

    tests = generate_spec_unit_tests(task_id, task_prompt, starter_code, llm_client, n_tests=n_tests)
    if not tests:
        return codes[0], CoSPlayTrace(
            task_id=task_id,
            rounds_run=0,
            candidates_generated=len(codes),
            tests_generated=0,
            best_pass_rate=0.0,
            tie_broken_by_consensus=False,
        )

    matrix = _evaluate_matrix(task_id, codes, tests, timeout_s=timeout_s)
    rounds_run = 1

    for _ in range(max(0, rounds - 1)):
        pass_rates = [sum(1 for p, _ in row if p) / len(tests) for row in matrix]
        if max(pass_rates) >= 1.0:
            break

        # Find highest-support non-trivial UT (0 < pass_count < len(codes))
        ut_supports = [sum(1 for r in range(len(codes)) if matrix[r][t][0]) for t in range(len(tests))]
        non_trivial = [t for t, s in enumerate(ut_supports) if 0 < s < len(codes)]
        target_ut = max(non_trivial, key=lambda t: ut_supports[t]) if non_trivial else 0

        # Repair lowest-scoring candidate that failed target_ut
        failing_cands = [c for c in range(len(codes)) if not matrix[c][target_ut][0]]
        if not failing_cands:
            break
        worst_c = min(failing_cands, key=lambda c: pass_rates[c])
        err_msg = matrix[worst_c][target_ut][1][:600]
        repair_prompt = (
            f"{base_user}\n\n## Current Candidate\n```python\n{codes[worst_c]}\n```\n\n"
            f"## Failing Unit Test\n```python\n{tests[target_ut]}\n```\n\n"
            f"## Failure Output\n```text\n{err_msg}\n```\n\n"
            "Fix the candidate to pass all spec requirements and output ```python ... ```."
        )
        repaired_raw = llm_client.complete(system_prompt, repair_prompt, temperature=0.2)
        repaired = extract_python_code(repaired_raw, fallback=codes[worst_c])
        ok, _ = check_syntax(repaired)
        audit = audit_python_source(repaired, filename=f"{task_id}_repaired.py")
        if ok and audit.passed:
            codes[worst_c] = repaired
            matrix = _evaluate_matrix(task_id, codes, tests, timeout_s=timeout_s)
        rounds_run += 1

    scores = [sum(1 for p, _ in row if p) / len(tests) for row in matrix]
    best_score = max(scores)
    tied = [idx for idx, s in enumerate(scores) if abs(s - best_score) < 1e-9]
    best_idx, tie_broken = _consensus_tiebreak(tied, matrix)

    return codes[best_idx], CoSPlayTrace(
        task_id=task_id,
        rounds_run=rounds_run,
        candidates_generated=len(codes),
        tests_generated=len(tests),
        best_pass_rate=round(best_score, 4),
        tie_broken_by_consensus=tie_broken,
    )
