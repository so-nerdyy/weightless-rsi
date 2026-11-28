"""Stale-Skills zero-LLM M_0 pre-flight probe runner (arXiv:2611.22525)."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

from core.schemas import PreflightProbe, SkillBundle, SkillProfile, utc_now_iso


def run_probe(probe: PreflightProbe, repo_root: Path) -> tuple[bool, str]:
    """Execute one deterministic pre-flight probe without any LLM calls."""
    if probe.type == "file_exists":
        if not probe.target:
            return False, "file_exists probe missing target"
        target_path = (repo_root / probe.target).resolve()
        try:
            target_path.relative_to(repo_root.resolve())
        except ValueError:
            return False, f"file_exists target escapes repo_root: {probe.target}"
        if target_path.exists():
            return True, f"exists: {probe.target}"
        return False, f"missing file: {probe.target}"

    if probe.type == "python_import":
        if not probe.target:
            return False, "python_import probe missing target"
        parts = probe.target.split(".")
        module_name = parts[0]
        try:
            mod = importlib.import_module(module_name)
            obj: object = mod
            for attr in parts[1:]:
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                else:
                    mod = importlib.import_module(".".join([module_name, attr]))
                    obj = mod
                    module_name = ".".join([module_name, attr])
            return True, f"imported: {probe.target}"
        except Exception as exc:
            return False, f"import failed for {probe.target}: {exc}"

    if probe.type == "cmd_exit_zero":
        if not probe.cmd:
            return False, "cmd_exit_zero probe missing cmd"
        cmd = list(probe.cmd)
        if cmd[0] in ("python", "python3"):
            cmd[0] = sys.executable
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=probe.timeout_s,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0:
                return True, f"cmd ok: {' '.join(cmd)}"
            return False, f"cmd exit {proc.returncode}: {proc.stderr.strip()[:200]}"
        except subprocess.TimeoutExpired:
            return False, f"cmd timed out after {probe.timeout_s}s"
        except Exception as exc:
            return False, f"cmd error: {exc}"

    return False, f"unsupported probe type: {probe.type}"


def check_skill(skill_dir: Path, repo_root: Path) -> tuple[bool, list[str]]:
    """Run all M_0 probes for a skill directory and update profile.json on drift."""
    profile_path = skill_dir / "profile.json"
    if not profile_path.exists():
        return False, [f"Missing profile.json in {skill_dir}"]

    profile = SkillProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    if profile.status == "retired":
        return False, [f"Skill '{profile.skill_id}' is retired"]

    failures: list[str] = []
    for probe in profile.preflight_probes:
        ok, msg = run_probe(probe, repo_root)
        if not ok:
            failures.append(msg)

    if failures:
        profile.status = "stale"
        profile.stats.staleness_failures += 1
        profile_path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return False, failures

    if profile.status != "active":
        profile.status = "active"
    profile.last_verified_at = utc_now_iso()
    profile_path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return True, []


def load_active_skills(
    skills_root: Path,
    repo_root: Path,
) -> tuple[list[SkillBundle], list[str]]:
    """Validate all skills via zero-LLM M_0 probes; return (active_bundles, stale_ids)."""
    if not skills_root.exists():
        return [], []

    active: list[SkillBundle] = []
    stale_ids: list[str] = []

    for entry in sorted(skills_root.iterdir()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        skill_md_path = entry / "SKILL.md"
        profile_path = entry / "profile.json"
        if not skill_md_path.exists() or not profile_path.exists():
            continue

        ok, _ = check_skill(entry, repo_root)
        profile = SkillProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
        if not ok:
            stale_ids.append(profile.skill_id)
            continue

        helper = entry / "helper.py"
        active.append(
            SkillBundle(
                skill_id=profile.skill_id,
                skill_md=skill_md_path.read_text(encoding="utf-8"),
                profile=profile,
                helper_path=str(helper.relative_to(repo_root)).replace("\\", "/") if helper.exists() else None,
            )
        )

    _sync_index(skills_root, active, stale_ids)
    return active, stale_ids


def _sync_index(skills_root: Path, active: list[SkillBundle], stale_ids: list[str]) -> None:
    index_path = skills_root / "index.json"
    payload = {
        "updated_at": utc_now_iso(),
        "active": [s.skill_id for s in active],
        "stale_or_retired": stale_ids,
    }
    index_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
