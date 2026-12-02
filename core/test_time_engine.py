"""Modular non-backprop Test-Time Inference, DISC Self-Debugging, and CoSPlay-MBR Engine.

All mechanisms operate strictly on frozen base weights (zero backprop/SFT/RL) and are portable
across A100, Colab Pro L4 (24GB), Kaggle T4x2, and CPU-only sandboxes.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.evaluator import eval_bcb_task, eval_lcb_task, eval_pytest_task
from core.api_probe import check_starter_constants_preserved, probe_starter_environment
from core.guard import SIMLesson, format_sim_context, retrieve_sim_lessons
from core.llm_client import LLMClient, OpenAICompatClient, call_llm
from core.schemas import SkillBundle
from core.steering import judgment_distribution_score
from harness.tool_wrappers import check_syntax, extract_python_code, format_skill_context, route_skills

_FIRST_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", flags=re.DOTALL)
_FIRST_GEN_RE = re.compile(r"```\s*\n(.*?)```", flags=re.DOTALL)

PLAN_SEEDS = [
    (
        "clean_spec",
        "Design a clean, idiomatic, exact specification-compliant implementation. "
        "Verify every argument type, return type, default value, and edge case before writing code.",
    ),
    (
        "edge_defensive",
        "Prioritize defensive edge-case handling: empty/singleton/boundary inputs, numerical precision, "
        "exact output formatting, exception types, and non-trivial corner cases.",
    ),
    (
        "algorithmic_alt",
        "Think of an alternative, asymptotically optimal algorithm or cleaner data-structure formulation "
        "that avoids subtle state bugs, quadratic blowups, or precision loss.",
    ),
]


@dataclass
class SolveConfig:
    mode: str = "baseline_v0"  # baseline_v0 | m1_hygiene | m2_disc_debug | m3_cosplay_mbr | m4_full_rsi
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 8192
    reasoning_effort_init: str | float | None = None
    reasoning_effort_repair: str | float | None = "medium"
    reasoning_effort_ut: str | float | None = "low"
    reasoning_effort_judge: str | float | None = "none"
    max_repair_rounds: int = 2
    cosplay_n_codes: int = 3
    cosplay_n_tests: int = 3
    cosplay_repair_rounds: int = 1
    use_skill_routing: bool = True
    skill_top_k: int = 1
    use_sim_memory: bool = False
    use_api_probe: bool = False
    use_judgment_dist: bool = True
    adaptive_fast_path: bool = True


@dataclass
class SolveTrace:
    task_id: str
    mode: str
    calls: int = 0
    fast_path_used: bool = False
    public_passed: bool | None = None
    repaired: bool = False
    cosplay_candidates: int = 0
    cosplay_valid_tests: int = 0
    best_ut_rate: float = 0.0
    used_skills: list[str] = field(default_factory=list)
    used_sim: list[str] = field(default_factory=list)


def _extract_first_block_v0(raw_response: str, fallback: str = "") -> str:
    """Original v0 code extractor (exact baseline reproduction)."""
    m = _FIRST_BLOCK_RE.search(raw_response)
    if m:
        return m.group(1).strip() + "\n"
    g = _FIRST_GEN_RE.search(raw_response)
    if g:
        return g.group(1).strip() + "\n"
    stripped = raw_response.strip()
    return (stripped + "\n") if stripped else fallback


def _build_task_user_prompt(
    task: dict[str, Any],
    active_skills: list[SkillBundle],
    sim_lessons: list[SIMLesson],
    cfg: SolveConfig,
    extra_directive: str = "",
) -> tuple[str, list[str], list[str]]:
    suite = task["suite"]
    cat = task.get("category", "")
    sections = [f"## Task: {task['task_id']}", task["prompt"].strip()]

    starter = (task.get("starter_code") or "").strip()
    if starter:
        sections.extend(["## Starter Code / Signature", f"```python\n{starter}\n```"])

    if suite == "bcb_hard":
        ep = task.get("entry_point", "task_func")
        libs = task.get("libs", [])
        sections.append(
            f"## Output Requirements\n"
            f"- Preserve ALL imports, constants, and exact function signatures from the starter code verbatim.\n"
            f"- Define `{ep}` using the starter libraries ({', '.join(libs) if libs else 'stdlib'}) rather than unimported optional backends or ad-hoc parsers.\n"
            f"- Match exact return types (e.g. tuple vs ndarray, int vs str) and do NOT apply unrequested rounding.\n"
            f"- Output one complete, self-contained ```python ... ``` code block containing all needed imports, constants, and `{ep}`."
        )
    elif suite == "lcb_v6":
        if task.get("testtype") == "functional":
            fn = task.get("func_name", "")
            sections.append(
                f"## Output Requirements\n"
                f"- Implement `class Solution` with method `{fn}` matching the starter signature.\n"
                f"- Include any needed `typing` or stdlib imports. Aim for optimal time/space complexity.\n"
                f"- Output one complete ```python ... ``` code block."
            )
        else:
            sections.append(
                "## Output Requirements\n"
                "- Write a complete standalone Python 3 script reading from `sys.stdin` and printing the exact output to `sys.stdout`.\n"
                "- Use fast I/O (`sys.stdin.buffer.read`) and optimal time/space complexity for large constraints.\n"
                "- Output one complete ```python ... ``` code block."
            )
    else:
        sections.append(
            "## Output Requirements\n"
            "- Implement the complete, self-contained `solution.py` matching all required signatures and edge cases.\n"
            "- Output one complete ```python ... ``` code block."
        )

    used_skills: list[str] = []
    if active_skills:
        chosen = (
            route_skills(task["prompt"], active_skills, category=cat, top_k=cfg.skill_top_k)
            if cfg.use_skill_routing
            else list(active_skills)
        )
        if chosen:
            used_skills = [s.skill_id for s in chosen]
            sections.extend(["## Verified Active Skills", format_skill_context(chosen)])

    used_sim: list[str] = []
    if cfg.use_sim_memory and sim_lessons:
        chosen_sim = retrieve_sim_lessons(task["prompt"], suite, cat, sim_lessons, top_k=3)
        if chosen_sim:
            used_sim = [l.lesson_id for l in chosen_sim]
            sections.append(format_sim_context(chosen_sim))

    if cfg.use_api_probe and suite == "bcb_hard" and starter:
        env_info = probe_starter_environment(starter, libs=task.get("libs"))
        if env_info:
            sections.append(f"## Verified Runtime Environment & Starter Contract\n{env_info}")

    if extra_directive:
        sections.append(f"## Strategy Directive\n{extra_directive}")

    return "\n\n".join(sections), used_skills, used_sim


def _run_local_public_check(task: dict[str, Any], code: str) -> tuple[bool, bool, str]:
    """Run strictly public/visible checks in an isolated sandbox.

    Returns `(has_public_tests, passed, diagnostic)`.
    Never accesses any hidden tests!
    """
    ok_syn, syn_msg = check_syntax(code)
    if not ok_syn:
        return True, False, syn_msg

    suite = task["suite"]
    if suite == "lcb_v6":
        pub_cases = task.get("public_cases") or []
        if not pub_cases:
            return False, True, ""
        res = eval_lcb_task(
            task_id=task["task_id"],
            category=task.get("category", ""),
            candidate_code=code,
            cases=pub_cases,
            testtype=task.get("testtype", "stdin"),
            func_name=task.get("func_name", ""),
            per_case_timeout_s=4.0,
            total_timeout_s=12.0,
            include_diagnostic=True,
        )
        return True, res.passed, res.diagnostic

    if task.get("public_test_code"):
        res = eval_pytest_task(
            task_id=task["task_id"],
            suite=suite,
            category=task.get("category", ""),
            candidate_code=code,
            test_code=task["public_test_code"],
            timeout_s=12,
            include_diagnostic=True,
        )
        return True, res.passed, res.diagnostic

    # For BigCodeBench-Hard (no public tests): verify clean import + entry_point definition + starter constants
    if suite == "bcb_hard":
        missing_consts = check_starter_constants_preserved(task.get("starter_code") or "", code)
        if missing_consts:
            return True, False, f"Dropped required starter module constant(s): {missing_consts}"
        ep = task.get("entry_point", "task_func")
        smoke_test = (
            "import unittest\n"
            "class _Smoke(unittest.TestCase):\n"
            f"    def test_exists(self):\n"
            f"        self.assertTrue(callable({ep}), 'Entry point {ep} missing or not callable')\n"
        )
        res = eval_bcb_task(task["task_id"], task.get("category", ""), code, smoke_test, timeout_s=8, include_diagnostic=True)
        return False, res.passed, res.diagnostic

    return False, True, ""


def _generate_spec_tests(
    task: dict[str, Any],
    llm_client: LLMClient,
    n_tests: int,
    slot_id: int | None = None,
    reasoning_effort: str | float | None = "low",
) -> list[str]:
    """Generate failure-oriented spec-derived unit tests strictly from task prompt + starter code."""
    suite = task["suite"]
    if suite == "lcb_v6":
        return _generate_lcb_edge_tests(task, llm_client, n_tests=n_tests, slot_id=slot_id, reasoning_effort=reasoning_effort)

    ep = task.get("entry_point", "task_func")
    if suite == "bcb_hard":
        sys_p = (
            "You are an adversarial QA engineer writing deterministic Python `unittest.TestCase` tests strictly "
            "from a function specification. Do NOT redefine the target function; assume it is already in scope "
            f"as `{ep}`. Use temporary directories (`tempfile.TemporaryDirectory`) for any file I/O, never make "
            "live internet requests, and set `matplotlib` backend to `Agg` if plotting. "
            "Output ONLY valid Python code inside one ```python ... ``` block."
        )
    else:
        sys_p = (
            "You are an adversarial QA engineer writing deterministic `pytest` unit tests strictly from a task "
            "specification. Import target symbols from `solution`. Output ONLY valid Python code inside one ```python ... ``` block."
        )

    focuses = [
        "core specification behavior and exact return types/values",
        "boundary, empty, zero, negative, and malformed input edge cases",
        "error handling, immutability, ordering, and non-trivial multi-step scenarios",
    ]
    tests: list[str] = []
    starter = (task.get("starter_code") or "").strip()
    for idx in range(n_tests):
        focus = focuses[idx % len(focuses)]
        u_p = (
            f"## Task: {task['task_id']}\n{task['prompt'].strip()}\n\n"
            + (f"## Starter Signature\n```python\n{starter}\n```\n\n" if starter else "")
            + f"## Adversarial Test Focus\nWrite 3-5 concise, 100% spec-guaranteed assertions targeting: {focus}. "
            "Only assert behaviors that are unambiguously required by the specification."
        )
        raw = call_llm(llm_client, sys_p, u_p, temperature=0.4, max_tokens=2048, slot_id=slot_id, reasoning_effort=reasoning_effort)
        code = extract_python_code(raw, fallback="")
        ok, _ = check_syntax(code)
        if ok and code.strip():
            # Reject tests that accidentally redefine entry_point
            if suite == "bcb_hard" and f"def {ep}(" in code:
                continue
            tests.append(code)
    return tests


def _generate_lcb_edge_tests(
    task: dict[str, Any],
    llm_client: LLMClient,
    n_tests: int,
    slot_id: int | None = None,
    reasoning_effort: str | float | None = "low",
) -> list[str]:
    """Generate small verified edge-case input/output JSON test lists for LiveCodeBench tasks."""
    tt = task.get("testtype", "stdin")
    sys_p = (
        "You are a competitive programming test designer. Given a problem statement and sample cases, "
        "design 4-6 small hand-verified edge-case test cases (minimal N, boundary values, tricky corner cases) "
        "where you are 100% certain of the exact expected output. "
        "Return ONLY valid JSON: {\"cases\": [{\"input\": \"...\", \"output\": \"...\"}, ...]}."
    )
    if tt == "functional":
        sys_p += " For functional problems, each input line is a JSON-encoded argument and output is JSON-encoded return value."
    u_p = f"## Problem\n{task['prompt'].strip()}\n\nGenerate {max(4, n_tests * 2)} small, 100%-certain edge cases in JSON."
    raw = call_llm(llm_client, sys_p, u_p, temperature=0.35, json_mode=True, max_tokens=2048, slot_id=slot_id, reasoning_effort=reasoning_effort)
    try:
        # Extract JSON object
        text = raw.strip()
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()
        obj = json.loads(text)
        cases = obj.get("cases", [])
        valid: list[str] = []
        for c in cases:
            if isinstance(c, dict) and isinstance(c.get("input"), str) and isinstance(c.get("output"), str):
                valid.append(json.dumps({"input": c["input"], "output": c["output"], "testtype": tt}))
        return valid[: max(4, n_tests * 2)]
    except Exception:
        return []


def _run_ut_matrix(
    task: dict[str, Any],
    codes: list[str],
    tests: list[str],
) -> list[list[tuple[bool, str]]]:
    suite = task["suite"]
    cat = task.get("category", "")
    matrix: list[list[tuple[bool, str]]] = []
    for c_code in codes:
        row: list[tuple[bool, str]] = []
        for t_item in tests:
            if suite == "bcb_hard":
                res = eval_bcb_task(task["task_id"], cat, c_code, t_item, timeout_s=10, include_diagnostic=True)
                row.append((res.passed, res.diagnostic))
            elif suite == "lcb_v6":
                case = json.loads(t_item)
                res = eval_lcb_task(
                    task["task_id"],
                    cat,
                    c_code,
                    cases=[case],
                    testtype=task.get("testtype", "stdin"),
                    func_name=task.get("func_name", ""),
                    per_case_timeout_s=3.0,
                    total_timeout_s=5.0,
                    include_diagnostic=True,
                )
                row.append((res.passed, res.diagnostic))
            else:
                res = eval_pytest_task(task["task_id"], suite, cat, c_code, t_item, timeout_s=10, include_diagnostic=True)
                row.append((res.passed, res.diagnostic))
        matrix.append(row)
    return matrix


def _lcb_output_consensus(task: dict[str, Any], codes: list[str], test_jsons: list[str]) -> list[float]:
    """Compute MBR output-consensus scores across candidates on generated inputs (ignores potentially noisy expected outputs!)."""
    if len(codes) <= 1 or not test_jsons:
        return [0.0] * len(codes)
    tt = task.get("testtype", "stdin")
    if tt != "stdin":
        return [0.0] * len(codes)

    inputs = [json.loads(t)["input"] for t in test_jsons[:6]]
    outputs_per_cand: list[list[str | None]] = []
    for code in codes:
        cand_outs: list[str | None] = []
        with tempfile.TemporaryDirectory(prefix="mbr_lcb_") as tmp:
            (Path(tmp) / "solution.py").write_text(code, encoding="utf-8")
            for inp in inputs:
                try:
                    proc = subprocess.run(
                        [sys.executable, "solution.py"],
                        input=inp,
                        cwd=tmp,
                        capture_output=True,
                        text=True,
                        timeout=2.5,
                        encoding="utf-8",
                        errors="replace",
                    )
                    cand_outs.append(proc.stdout.strip() if proc.returncode == 0 else None)
                except Exception:
                    cand_outs.append(None)
        outputs_per_cand.append(cand_outs)

    scores = [0.0] * len(codes)
    for inp_idx in range(len(inputs)):
        col = [outputs_per_cand[c][inp_idx] for c in range(len(codes)) if outputs_per_cand[c][inp_idx] is not None]
        if not col:
            continue
        counts = Counter(col)
        for c in range(len(codes)):
            out = outputs_per_cand[c][inp_idx]
            if out is not None:
                scores[c] += counts[out] / len(codes)
    return [round(s / len(inputs), 4) for s in scores]


def _judge_candidate_ram(
    task: dict[str, Any],
    code: str,
    llm_client: LLMClient,
    slot_id: int | None = None,
    reasoning_effort: str | float | None = "none",
) -> float:
    """Layer-1/7 Judgment Distribution tie-breaker (arXiv:2503.03064) using token logprobs."""
    if not isinstance(llm_client, OpenAICompatClient):
        return 3.0
    sys_p = (
        "You are a strict code verification judge. Rate how likely the candidate Python code is "
        "to pass all hidden edge-case and performance tests for the given specification on an integer scale "
        "1 (broken) to 5 (flawless). Output ONLY a single digit 1, 2, 3, 4, or 5."
    )
    u_p = f"## Spec\n{task['prompt'][:2500]}\n\n## Candidate Code\n```python\n{code[:4000]}\n```\n\nScore (1-5):"
    try:
        res = llm_client.complete_with_meta(
            system_prompt=sys_p,
            user_prompt=u_p,
            temperature=0.0,
            max_tokens=512,
            slot_id=slot_id,
            logprobs=True,
            top_logprobs=10,
            reasoning_effort=reasoning_effort,
        )
        jd = judgment_distribution_score(res.logprobs)
        if jd is not None:
            return jd[1]  # risk-averse mean RAM
        m = re.search(r"[1-5]", res.content)
        return float(m.group(0)) if m else 3.0
    except Exception:
        return 3.0


def solve_benchmark_task(
    task: dict[str, Any],
    system_prompt: str,
    active_skills: list[SkillBundle],
    llm_client: LLMClient,
    cfg: SolveConfig,
    sim_lessons: list[SIMLesson] | None = None,
    slot_id: int | None = None,
) -> tuple[str, SolveTrace]:
    """Solve one benchmark task under the specified ablation mode."""
    tid = task["task_id"]
    starter = task.get("starter_code") or ""
    sim_list = sim_lessons or []
    trace = SolveTrace(task_id=tid, mode=cfg.mode)

    # ---- MODE 0: Exact Baseline v0 (reproduces untouched starter repo harness) ----
    if cfg.mode == "baseline_v0":
        skill_block = format_skill_context(active_skills)
        sections = [f"## Task: {tid}", task["prompt"].strip()]
        if starter.strip():
            sections.extend(["## Starter Code", f"```python\n{starter.strip()}\n```"])
        if skill_block:
            sections.extend(["## Verified Active Skills", skill_block])
        raw = call_llm(llm_client, system_prompt, "\n\n".join(sections), temperature=cfg.temperature, max_tokens=cfg.max_tokens, slot_id=slot_id)
        trace.calls += 1
        trace.used_skills = [s.skill_id for s in active_skills]
        code = _extract_first_block_v0(raw, fallback=starter)
        ok, _ = check_syntax(code)
        return (code if ok else starter), trace

    # ---- MODE 1+: Hygiene & Domain-Aware Prompting ----
    user_prompt, used_skills, used_sim = _build_task_user_prompt(task, active_skills, sim_list, cfg)
    trace.used_skills = used_skills
    trace.used_sim = used_sim

    raw = call_llm(
        llm_client, system_prompt, user_prompt,
        temperature=cfg.temperature, max_tokens=cfg.max_tokens,
        slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_init,
        auto_recover_truncation=(cfg.mode != "baseline_v0"),
    )
    trace.calls += 1
    code = extract_python_code(raw, fallback=starter)
    ok_syn, syn_err = check_syntax(code)
    if not ok_syn:
        fix_prompt = (
            f"{user_prompt}\n\n## Previous Attempt (Syntax Error)\n```python\n{code[:3500]}\n```\n\n"
            f"## Syntax Error\n{syn_err}\n\nReturn the complete fixed Python code in a single ```python ... ``` block."
        )
        raw_fix = call_llm(
            llm_client, system_prompt, fix_prompt,
            temperature=0.3, max_tokens=cfg.max_tokens,
            slot_id=slot_id, reasoning_effort="low",
            auto_recover_truncation=True,
        )
        trace.calls += 1
        fixed = extract_python_code(raw_fix, fallback=code)
        if check_syntax(fixed)[0]:
            code = fixed
            trace.repaired = True

    if cfg.mode == "m1_hygiene":
        return code, trace

    # ---- MODE 2: DISC Execution-Guided Self-Debugging ----
    has_pub, pub_ok, diag = _run_local_public_check(task, code)
    # For BigCodeBench-Hard (which has no public tests), synthesize 1 spec-contract test and verify locally!
    bcb_smoke_tests: list[str] = []
    if task["suite"] == "bcb_hard" and pub_ok:
        bcb_smoke_tests = _generate_spec_tests(task, llm_client, n_tests=1, slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_ut)
        trace.calls += 1
        if bcb_smoke_tests:
            m0 = _run_ut_matrix(task, [code], bcb_smoke_tests)
            if not m0[0][0][0]:
                # Only treat as a candidate failure if the error looks like a candidate bug (not test SyntaxError)
                d_low = m0[0][0][1].lower()
                if "syntaxerror" not in d_low:
                    pub_ok = False
                    diag = f"Spec self-test failed:\n{m0[0][0][1]}"

    trace.public_passed = pub_ok if has_pub else None

    for _round in range(cfg.max_repair_rounds):
        if pub_ok:
            break
        repair_u = (
            f"{user_prompt}\n\n## Previous Candidate\n```python\n{code[:4500]}\n```\n\n"
            f"## Local Execution Diagnostic\n```text\n{diag[:1400]}\n```\n\n"
            "First diagnose the exact root cause of the failure (algorithm, boundary case, API usage, return type, or I/O format), "
            "then output the complete corrected Python implementation inside a single ```python ... ``` block."
        )
        raw_rep = call_llm(
            llm_client, system_prompt, repair_u,
            temperature=max(0.4, cfg.temperature), max_tokens=cfg.max_tokens,
            slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_repair,
            auto_recover_truncation=True,
        )
        trace.calls += 1
        cand = extract_python_code(raw_rep, fallback=code)
        _, cand_ok, cand_diag = _run_local_public_check(task, cand)
        if cand_ok and bcb_smoke_tests:
            m_rep = _run_ut_matrix(task, [cand], bcb_smoke_tests)
            if not m_rep[0][0][0] and "syntaxerror" not in m_rep[0][0][1].lower():
                cand_ok = False
                cand_diag = f"Spec self-test failed:\n{m_rep[0][0][1]}"
        if cand_ok or (check_syntax(cand)[0] and not check_syntax(code)[0]):
            code, pub_ok, diag = cand, cand_ok, cand_diag
            trace.repaired = True
        else:
            if check_syntax(cand)[0]:
                code, diag = cand, cand_diag
        if has_pub:
            trace.public_passed = pub_ok

    if cfg.mode == "m2_disc_debug":
        return code, trace

    # ---- MODE 3/4: Full CoSPlay + Output-Consensus MBR + Judgment Distribution + Adaptive Router ----
    # Adaptive fast path: for tasks with real public tests that already passed on first try AND are not LCB hard,
    # run 1 lightweight adversarial UT verification check; if it passes, skip full multi-candidate expansion!
    is_lcb_hard = task["suite"] == "lcb_v6" and "hard" in task.get("category", "")
    if cfg.adaptive_fast_path and has_pub and pub_ok and not is_lcb_hard and not trace.repaired:
        quick_tests = _generate_spec_tests(task, llm_client, n_tests=1, slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_ut)
        trace.calls += 1
        if quick_tests:
            q_mat = _run_ut_matrix(task, [code], quick_tests)
            q_pass = sum(1 for ok, _ in q_mat[0] if ok) / len(quick_tests)
            if q_pass >= 0.99:
                trace.fast_path_used = True
                trace.cosplay_candidates = 1
                trace.cosplay_valid_tests = len(quick_tests)
                trace.best_ut_rate = 1.0
                return code, trace

    # Generate diverse plan-seeded candidates (candidate 0 is our already-debugged code!)
    codes: list[str] = [code]
    pub_flags: list[bool] = [pub_ok]
    for c_idx in range(1, cfg.cosplay_n_codes):
        _seed_name, seed_dir = PLAN_SEEDS[c_idx % len(PLAN_SEEDS)]
        u_div, _, _ = _build_task_user_prompt(task, active_skills, sim_list, cfg, extra_directive=seed_dir)
        temp_c = min(1.0, cfg.temperature + 0.1 * c_idx)
        raw_c = call_llm(
            llm_client, system_prompt, u_div,
            temperature=temp_c, max_tokens=cfg.max_tokens,
            slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_init,
            auto_recover_truncation=True,
        )
        trace.calls += 1
        cand_c = extract_python_code(raw_c, fallback=starter)
        if check_syntax(cand_c)[0]:
            _, c_pub_ok, c_diag = _run_local_public_check(task, cand_c)
            # One fast local repair if it fails public check
            if not c_pub_ok:
                rep_c = call_llm(
                    llm_client,
                    system_prompt,
                    f"{u_div}\n\n## Candidate\n```python\n{cand_c[:4000]}\n```\n\n## Failure\n```text\n{c_diag[:1200]}\n```\n\nFix and output ```python ... ```.",
                    temperature=0.5,
                    max_tokens=cfg.max_tokens,
                    slot_id=slot_id,
                    reasoning_effort=cfg.reasoning_effort_repair,
                    auto_recover_truncation=True,
                )
                trace.calls += 1
                cand_c2 = extract_python_code(rep_c, fallback=cand_c)
                if check_syntax(cand_c2)[0]:
                    _, c2_ok, _ = _run_local_public_check(task, cand_c2)
                    if c2_ok or not c_pub_ok:
                        cand_c, c_pub_ok = cand_c2, c2_ok
            codes.append(cand_c)
            pub_flags.append(c_pub_ok)

    # Synthesize failure-oriented adversarial spec UTs
    tests = _generate_spec_tests(task, llm_client, n_tests=cfg.cosplay_n_tests, slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_ut)
    trace.calls += cfg.cosplay_n_tests if task["suite"] != "lcb_v6" else 1
    trace.cosplay_candidates = len(codes)

    if not tests:
        # Pick first candidate passing public tests
        best_idx = next((i for i, ok in enumerate(pub_flags) if ok), 0)
        return codes[best_idx], trace

    matrix = _run_ut_matrix(task, codes, tests)

    # Filter out broken tests (tests that fail on ALL candidates with SyntaxError/NameError/AttributeError inside test code)
    valid_t_indices: list[int] = []
    for t_idx in range(len(tests)):
        any_passed = any(matrix[c][t_idx][0] for c in range(len(codes)))
        if any_passed:
            valid_t_indices.append(t_idx)
        else:
            # Keep if at least one failure looks like a real AssertionError / Wrong Answer rather than broken test syntax
            diags = " ".join(matrix[c][t_idx][1] for c in range(len(codes))).lower()
            if "assertionerror" in diags or "wrong answer" in diags or "fail:" in diags:
                valid_t_indices.append(t_idx)

    if not valid_t_indices:
        valid_t_indices = list(range(len(tests)))
    trace.cosplay_valid_tests = len(valid_t_indices)

    # CoSPlay targeted co-refinement round on highest-discrimination UT
    for _ in range(cfg.cosplay_repair_rounds):
        ut_rates = [sum(1 for t in valid_t_indices if matrix[c][t][0]) / len(valid_t_indices) for c in range(len(codes))]
        if any(pub_flags[c] and ut_rates[c] >= 0.999 for c in range(len(codes))):
            break
        # Find highest-support non-trivial UT (0 < support < N_c)
        supports = {t: sum(1 for c in range(len(codes)) if matrix[c][t][0]) for t in valid_t_indices}
        non_triv = [t for t, s in supports.items() if 0 < s < len(codes)]
        target_t = max(non_triv, key=lambda t: supports[t]) if non_triv else valid_t_indices[0]
        failing_c = [c for c in range(len(codes)) if not matrix[c][target_t][0]]
        if not failing_c:
            break
        # Repair the best-performing candidate that failed target_t (closest to 100%!)
        cand_idx = max(failing_c, key=lambda c: (1 if pub_flags[c] else 0, ut_rates[c]))
        err_out = matrix[cand_idx][target_t][1][:1000]
        rep_prompt = (
            f"{user_prompt}\n\n## Current Candidate\n```python\n{codes[cand_idx][:4200]}\n```\n\n"
            f"## Failing Spec Test\n```text\n{tests[target_t][:1200]}\n```\n\n"
            f"## Failure Output\n```text\n{err_out}\n```\n\n"
            "Check if this reveals a genuine bug in your candidate against the specification. If so, fix it cleanly "
            "without breaking other requirements and output the full corrected ```python ... ``` code."
        )
        rep_raw = call_llm(
            llm_client, system_prompt, rep_prompt,
            temperature=0.4, max_tokens=cfg.max_tokens,
            slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_repair,
            auto_recover_truncation=True,
        )
        trace.calls += 1
        rep_code = extract_python_code(rep_raw, fallback=codes[cand_idx])
        if check_syntax(rep_code)[0]:
            _, rep_pub_ok, _ = _run_local_public_check(task, rep_code)
            if rep_pub_ok or not pub_flags[cand_idx]:
                rep_row = _run_ut_matrix(task, [rep_code], tests)[0]
                old_rate = ut_rates[cand_idx]
                new_rate = sum(1 for t in valid_t_indices if rep_row[t][0]) / len(valid_t_indices)
                if (rep_pub_ok and not pub_flags[cand_idx]) or new_rate >= old_rate:
                    codes[cand_idx] = rep_code
                    pub_flags[cand_idx] = rep_pub_ok
                    matrix[cand_idx] = rep_row
                    trace.repaired = True

    # Final candidate selection: (1) public_pass, (2) valid UT pass rate, (3) MBR output consensus, (4) Judgment Distribution RAM
    ut_rates = [sum(1 for t in valid_t_indices if matrix[c][t][0]) / len(valid_t_indices) for c in range(len(codes))]
    mbr_scores = _lcb_output_consensus(task, codes, tests) if task["suite"] == "lcb_v6" else [0.0] * len(codes)

    # Pass-vector consensus across valid tests
    sigs = [tuple(matrix[c][t][0] for t in valid_t_indices) for c in range(len(codes))]
    sig_counts = Counter(sigs)

    composite = [
        (
            1.0 if pub_flags[c] else 0.0,
            round(ut_rates[c] + 0.25 * mbr_scores[c], 4),
            sig_counts[sigs[c]],
        )
        for c in range(len(codes))
    ]
    best_key = max(composite)
    tied = [c for c, k in enumerate(composite) if k[:2] == best_key[:2]]
    if len(tied) > 1 and cfg.use_judgment_dist:
        ram_scores = {c: _judge_candidate_ram(task, codes[c], llm_client, slot_id=slot_id, reasoning_effort=cfg.reasoning_effort_judge) for c in tied}
        trace.calls += len(tied)
        best_idx = max(tied, key=lambda c: (ram_scores[c], composite[c][2]))
    else:
        best_idx = max(tied, key=lambda c: composite[c][2])

    trace.best_ut_rate = round(ut_rates[best_idx], 4)
    trace.public_passed = pub_flags[best_idx] if has_pub else None
    return codes[best_idx], trace
