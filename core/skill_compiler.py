"""Layer 5: CoEvoSkills + Stale-Skills repair-first / rebuild-fallback compiler (arXiv:2604.01687, 2611.22525)."""

from __future__ import annotations

import json
from pathlib import Path

from core.llm_client import LLMClient
from core.policy import load_mutable_rules, validate_changed_paths
from core.preflight import check_skill
from core.schemas import PreflightProbe, SkillProfile, SkillRepairRecord, utc_now_iso


def _extract_json(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch == "{":
                try:
                    obj, _ = decoder.raw_decode(text, idx)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
        return None


def repair_or_rebuild_stale_skill(
    skill_dir: Path,
    repo_root: Path,
    failures: list[str],
    llm_client: LLMClient,
) -> SkillRepairRecord:
    """Repair drifted skill assumptions first; fall back to clean rebuild if probes still fail."""
    profile_path = skill_dir / "profile.json"
    skill_md_path = skill_dir / "SKILL.md"
    if not profile_path.exists():
        return SkillRepairRecord(skill_id=skill_dir.name, action="skipped", probes_passed=False, notes="Missing profile.json")

    profile = SkillProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    if profile.status == "retired":
        return SkillRepairRecord(skill_id=profile.skill_id, action="skipped", probes_passed=False, notes="Skill retired")

    rules = load_mutable_rules(repo_root / "config" / "mutable_paths.yaml")
    rel_dir = skill_dir.relative_to(repo_root).as_posix()
    if not validate_changed_paths([f"{rel_dir}/SKILL.md", f"{rel_dir}/profile.json"], rules).passed:
        return SkillRepairRecord(skill_id=profile.skill_id, action="skipped", probes_passed=False, notes="Path outside mutable allowlist")

    sys_prompt = (
        "You repair stale agent skills. Return ONLY JSON with keys "
        "`skill_md` (string) and `preflight_probes` (list of probe objects using stdlib-safe checks)."
    )
    user_prompt = json.dumps(
        {
            "skill_id": profile.skill_id,
            "current_skill_md": skill_md_path.read_text(encoding="utf-8") if skill_md_path.exists() else "",
            "current_probes": [p.model_dump() for p in profile.preflight_probes],
            "probe_failures": failures,
        },
        indent=2,
    )
    parsed = _extract_json(llm_client.complete(sys_prompt, user_prompt))
    if parsed and "skill_md" in parsed and isinstance(parsed.get("preflight_probes"), list):
        try:
            new_probes = [PreflightProbe.model_validate(p) for p in parsed["preflight_probes"]]
            skill_md_path.write_text(str(parsed["skill_md"]).strip() + "\n", encoding="utf-8")
            profile.preflight_probes = new_probes
            profile.version += 1
            profile.status = "repairing"
            profile_path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
            ok, post_failures = check_skill(skill_dir, repo_root)
            if ok:
                return SkillRepairRecord(
                    skill_id=profile.skill_id,
                    action="repaired",
                    probes_passed=True,
                    notes="Repaired skill and passed M_0 preflight",
                )
            failures = post_failures
        except Exception:
            pass

    # Rebuild fallback: reset to clean minimal SKILL.md + deterministic file_exists probe
    fallback_md = (
        f"# Skill: {profile.skill_id}\n\n"
        "Rebuilt after preflight drift. Follow task specification strictly and validate edge cases.\n"
    )
    skill_md_path.write_text(fallback_md, encoding="utf-8")
    profile.preflight_probes = [
        PreflightProbe(type="file_exists", target=f"{rel_dir}/SKILL.md"),
    ]
    profile.version += 1
    profile.status = "repairing"
    profile_path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    ok, final_failures = check_skill(skill_dir, repo_root)
    return SkillRepairRecord(
        skill_id=profile.skill_id,
        action="rebuilt",
        probes_passed=ok,
        notes="Rebuilt with clean M_0 probe" if ok else f"Rebuild failed: {final_failures}",
    )


def synthesize_skill_from_win(
    task_id: str,
    category: str,
    task_prompt: str,
    winning_code: str,
    skills_root: Path,
    repo_root: Path,
    llm_client: LLMClient,
) -> SkillRepairRecord:
    """Distill a reusable SKILL.md + M_0 probe from a newly solved dev task."""
    skill_id = f"{category}_{task_id}".lower().replace("-", "_")[:48]
    skill_dir = skills_root / skill_id
    rel_dir = f"skills/{skill_id}"

    rules = load_mutable_rules(repo_root / "config" / "mutable_paths.yaml")
    if not validate_changed_paths([f"{rel_dir}/SKILL.md", f"{rel_dir}/profile.json"], rules).passed:
        return SkillRepairRecord(skill_id=skill_id, action="skipped", probes_passed=False, notes="Disallowed path")

    sys_prompt = (
        "Distill a concise reusable coding skill from this solved task. Return ONLY JSON with keys "
        "`skill_md` (concise markdown rules, <= 12 lines) and `python_imports` (list of stdlib module names used)."
    )
    user_prompt = json.dumps(
        {
            "task_id": task_id,
            "category": category,
            "task_prompt": task_prompt[:1500],
            "winning_code": winning_code[:2000],
        },
        indent=2,
    )
    parsed = _extract_json(llm_client.complete(sys_prompt, user_prompt))
    if not parsed or not parsed.get("skill_md"):
        return SkillRepairRecord(skill_id=skill_id, action="skipped", probes_passed=False, notes="LLM did not return valid skill JSON")

    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(str(parsed["skill_md"]).strip() + "\n", encoding="utf-8")

    probes = [PreflightProbe(type="file_exists", target=f"{rel_dir}/SKILL.md")]
    for mod in list(parsed.get("python_imports", []))[:3]:
        if isinstance(mod, str) and mod.replace("_", "").isalnum():
            probes.append(PreflightProbe(type="python_import", target=mod))

    profile = SkillProfile(
        skill_id=skill_id,
        version=1,
        status="active",
        created_git_sha="synthesized",
        last_verified_at=utc_now_iso(),
        preflight_probes=probes,
    )
    (skill_dir / "profile.json").write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    ok, post_failures = check_skill(skill_dir, repo_root)
    return SkillRepairRecord(
        skill_id=skill_id,
        action="synthesized",
        probes_passed=ok,
        notes="Synthesized and passed M_0" if ok else f"Failed M_0: {post_failures}",
    )
