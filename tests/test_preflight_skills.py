import shutil
from pathlib import Path

from core.preflight import check_skill, load_active_skills
from core.schemas import SkillProfile
from kaggle.batch_eval_consolidate import consolidate_skills


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_seed_skills_pass_preflight_in_temp_copy(tmp_path: Path):
    shutil.copytree(REPO_ROOT / "skills", tmp_path / "skills")
    active, stale = load_active_skills(tmp_path / "skills", tmp_path)
    assert stale == []
    active_ids = {s.skill_id for s in active}
    assert {"cli_io_resilience", "python_complexity_audit"}.issubset(active_ids)


def test_drifted_skill_marked_stale_and_retired_after_threshold(tmp_path: Path):
    shutil.copytree(REPO_ROOT / "skills", tmp_path / "skills")
    # Simulate environment drift: delete helper.py required by python_complexity_audit M_0 probes
    (tmp_path / "skills" / "python_complexity_audit" / "helper.py").unlink()

    ok, failures = check_skill(tmp_path / "skills" / "python_complexity_audit", tmp_path)
    assert ok is False
    assert any("missing file" in f for f in failures)

    active, stale = load_active_skills(tmp_path / "skills", tmp_path)
    assert "python_complexity_audit" in stale
    active_ids = {s.skill_id for s in active}
    assert "cli_io_resilience" in active_ids
    assert "python_complexity_audit" not in active_ids

    profile_path = tmp_path / "skills" / "python_complexity_audit" / "profile.json"
    profile = SkillProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    assert profile.status == "stale"
    assert profile.stats.staleness_failures == 2

    summary = consolidate_skills(tmp_path / "skills", tmp_path, stale_retire_threshold=3)
    profile_after = SkillProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    assert profile_after.stats.staleness_failures == 3
    assert profile_after.status == "retired"
    assert summary.pruned_skills == ["python_complexity_audit"]
