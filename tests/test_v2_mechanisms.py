"""Unit tests for v2 non-backprop RSI upgrades: GUARD, SIM, Judgment Distribution, skill routing, extractor, and evaluator isolation."""

from __future__ import annotations

from core.guard import SIMLesson, guard_soft_hurt_gate, retrieve_sim_lessons
from core.schemas import SkillBundle, SkillProfile
from core.steering import judgment_distribution_score
from harness.tool_wrappers import extract_python_code, route_skills
from benchmarks.evaluator import evaluate_solutions


def test_extract_python_code_prefers_last_valid_block():
    raw = (
        "Let's trace an example first:\n"
        "```python\n"
        "x = 1 + 1\n"
        "```\n"
        "Now here is the final solution:\n"
        "```python\n"
        "def solve(n):\n"
        "    return n * 2\n"
        "```\n"
    )
    code = extract_python_code(raw)
    assert "def solve(n):" in code
    assert "x = 1 + 1" not in code


def test_judgment_distribution_ram_eliminates_ties():
    lp_confident_5 = [
        {"token": "5", "top_logprobs": [{"token": "5", "logprob": -0.05}, {"token": "4", "logprob": -3.2}]}
    ]
    lp_uncertain_5 = [
        {"token": "5", "top_logprobs": [{"token": "5", "logprob": -0.6}, {"token": "2", "logprob": -0.9}]}
    ]
    m1, ram1 = judgment_distribution_score(lp_confident_5)
    m2, ram2 = judgment_distribution_score(lp_uncertain_5)
    assert m1 > m2
    assert ram1 > ram2
    assert ram2 < m2  # downside risk penalty


def test_guard_soft_hurt_blocks_category_regression():
    d_reject = guard_soft_hurt_gate(
        parent_agg=0.60,
        cand_agg=0.65,
        parent_cats={"algo": 0.70, "cli": 0.50},
        cand_cats={"algo": 0.55, "cli": 0.75},
        max_cat_regret=0.05,
    )
    assert not d_reject.accepted
    assert d_reject.regressed_categories

    d_accept = guard_soft_hurt_gate(
        parent_agg=0.60,
        cand_agg=0.66,
        parent_cats={"algo": 0.70, "cli": 0.50},
        cand_cats={"algo": 0.70, "cli": 0.62},
        max_cat_regret=0.05,
    )
    assert d_accept.accepted


def test_skill_routing_and_sim_retrieval():
    s_cli = SkillBundle(
        skill_id="cli_io_resilience",
        skill_md="Handle gzip JSONL streaming CLI flags exit codes malformed lines",
        profile=SkillProfile(skill_id="cli_io_resilience"),
    )
    s_sci = SkillBundle(
        skill_id="scientific_numerical",
        skill_md="Sparse matrix CSR pagerank RK45 ODE tolerance numerical stability",
        profile=SkillProfile(skill_id="scientific_numerical"),
    )
    chosen = route_skills("Implement sparse CSR PageRank with numerical convergence tolerance", [s_cli, s_sci], category="scientific_computing", top_k=1)
    assert [s.skill_id for s in chosen] == ["scientific_numerical"]

    lessons = [
        SIMLesson("l1", "lcb_v6", "all", "io_perf", "Use sys.stdin.buffer.read for fast competitive stdin", ["stdin", "fast"]),
        SIMLesson("l2", "bcb_hard", "bcb_data_viz", "mpl", "Close matplotlib figures and use Agg backend", ["matplotlib", "plot"]),
    ]
    got = retrieve_sim_lessons("Read N integers from stdin and compute DP", "lcb_v6", "lcb_hard_stdin", lessons, top_k=1)
    assert [l.lesson_id for l in got] == ["l1"]


def test_heldout_evaluator_strips_diagnostics():
    specs = [
        {
            "task_id": "t1",
            "suite": "bcb_hard",
            "category": "bcb_general_py",
            "test_code": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(task_func(), 'SECRET_EXPECTED_TOKEN_999')\n",
            "timeout_s": 5,
        }
    ]
    dev_v = evaluate_solutions("r1", "dev", {"t1": "def task_func(): return 'wrong'\n"}, specs, max_workers=1)
    held_v = evaluate_solutions("r1", "heldout", {"t1": "def task_func(): return 'wrong'\n"}, specs, max_workers=1)
    assert "SECRET_EXPECTED_TOKEN_999" in dev_v.details[0].diagnostic
    assert held_v.details[0].diagnostic == ""
    assert held_v.hmac_sha256 != ""
