import json
import random
import shutil
from pathlib import Path

from core.gepa import is_dominated, non_dominated_frontier, pareto_select, propose_gepa_mutation, update_frontier
from core.preflight import check_skill
from core.schemas import ParetoCandidate
from core.skill_compiler import repair_or_rebuild_stale_skill, synthesize_skill_from_win


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gepa_pareto_dominance_and_frontier_persistence(tmp_path: Path):
    c_dom = ParetoCandidate(
        candidate_id="c1",
        artifact_path="harness/system_prompt.md",
        artifact_text="v1",
        aggregate_score=0.5,
        category_scores={"algo": 0.5, "cli": 0.5},
    )
    c_a = ParetoCandidate(
        candidate_id="c2",
        artifact_path="harness/system_prompt.md",
        artifact_text="v2",
        aggregate_score=0.75,
        category_scores={"algo": 1.0, "cli": 0.5},
    )
    c_b = ParetoCandidate(
        candidate_id="c3",
        artifact_path="harness/system_prompt.md",
        artifact_text="v3",
        aggregate_score=0.75,
        category_scores={"algo": 0.5, "cli": 1.0},
    )
    assert is_dominated(c_dom, c_a) is True
    assert is_dominated(c_a, c_b) is False

    frontier = non_dominated_frontier([c_dom, c_a, c_b])
    assert {c.candidate_id for c in frontier} == {"c2", "c3"}

    picked = pareto_select(frontier, rng=random.Random(42))
    assert picked.candidate_id in {"c2", "c3"}

    pool_path = tmp_path / "pareto_pool.json"
    update_frontier(pool_path, c_dom)
    persisted = update_frontier(pool_path, c_a)
    assert [c.candidate_id for c in persisted] == ["c2"]


def test_gepa_mutation_and_skill_repair_and_synthesis(tmp_path: Path):
    shutil.copytree(REPO_ROOT / "config", tmp_path / "config")
    shutil.copytree(REPO_ROOT / "skills", tmp_path / "skills")

    # Break python_complexity_audit so it becomes stale
    (tmp_path / "skills" / "python_complexity_audit" / "helper.py").unlink()
    ok, failures = check_skill(tmp_path / "skills" / "python_complexity_audit", tmp_path)
    assert ok is False

    class MockSkillLLM:
        def complete(self, system_prompt: str, user_prompt: str, temperature=None) -> str:
            if "GEPA" in system_prompt:
                return "```markdown\nImproved system prompt\n```"
            if "repair stale agent skills" in system_prompt:
                return json.dumps(
                    {
                        "skill_md": "# Repaired Complexity Skill\nUse O(N log N) sorting.\n",
                        "preflight_probes": [
                            {"type": "python_import", "target": "collections.OrderedDict"},
                            {"type": "file_exists", "target": "skills/python_complexity_audit/SKILL.md"},
                        ],
                    }
                )
            return json.dumps(
                {
                    "skill_md": "# Cron Validation Skill\nCheck 5 fields and bounds.\n",
                    "python_imports": ["datetime"],
                }
            )

    llm = MockSkillLLM()
    parent = ParetoCandidate(
        candidate_id="p0",
        artifact_path="harness/system_prompt.md",
        artifact_text="old",
        aggregate_score=0.5,
    )
    assert propose_gepa_mutation(parent, "failed cli", llm).strip() == "Improved system prompt"

    rep = repair_or_rebuild_stale_skill(tmp_path / "skills" / "python_complexity_audit", tmp_path, failures, llm)
    assert rep.action == "repaired"
    assert rep.probes_passed is True

    synth = synthesize_skill_from_win(
        task_id="spec_cron_validator",
        category="test_verifier",
        task_prompt="Validate 5-field cron expressions",
        winning_code="from datetime import datetime\n",
        skills_root=tmp_path / "skills",
        repo_root=tmp_path,
        llm_client=llm,
    )
    assert synth.action == "synthesized"
    assert synth.probes_passed is True
