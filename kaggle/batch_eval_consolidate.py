"""Kaggle GPU batch regression (k-rollout stability) & offline Stale-Skills consolidation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from core.dream_replay import replay_tree_offline
from core.git_ops import GitOps
from core.llm_client import LLMClient, OpenAICompatClient
from core.loop import load_stack_config, run_harness_on_dev
from core.modal_client import LocalSandboxVerifier, ModalVerifierClient, VerifierClient
from core.preflight import load_active_skills
from core.schemas import (
    BatchRegressionReport,
    DreamPolicyResult,
    EvalRequest,
    SkillConsolidationSummary,
    SkillProfile,
    utc_now_iso,
)


def consolidate_skills(skills_root: Path, repo_root: Path, stale_retire_threshold: int) -> SkillConsolidationSummary:
    """Run zero-LLM M_0 preflight checks and retire persistently stale skills."""
    active_bundles, stale_ids = load_active_skills(skills_root, repo_root)
    pruned: list[str] = []
    repaired: list[str] = []

    for skill_id in stale_ids:
        profile_path = skills_root / skill_id / "profile.json"
        if not profile_path.exists():
            continue
        profile = SkillProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
        if profile.stats.staleness_failures >= stale_retire_threshold:
            profile.status = "retired"
            profile.last_verified_at = utc_now_iso()
            profile_path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
            pruned.append(skill_id)

    return SkillConsolidationSummary(
        pruned_skills=sorted(pruned),
        repaired_skills=sorted(repaired),
        active_skills=[s.skill_id for s in active_bundles],
    )


def run_batch_regression(
    repo_root: Path,
    verifier: VerifierClient,
    llm_client: LLMClient,
    rollouts_k: int = 3,
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    stale_retire_threshold: int = 3,
) -> BatchRegressionReport:
    """Execute k independent rollouts over dev & held-out suites + skill consolidation."""
    git_ops = GitOps(repo_root)
    sha = git_ops.current_sha()
    consolidation = consolidate_skills(repo_root / "skills", repo_root, stale_retire_threshold)
    active_skills, _ = load_active_skills(repo_root / "skills", repo_root)

    dev_scores: list[float] = []
    heldout_scores: list[float] = []
    task_pass_matrix: dict[str, list[bool]] = {}
    regressions = 0

    for k in range(rollouts_k):
        solutions, violations = run_harness_on_dev(repo_root, active_skills, llm_client)
        if violations:
            dev_scores.append(0.0)
            heldout_scores.append(0.0)
            regressions += 1
            continue

        dev_v = verifier.eval_dev(EvalRequest(node_id=f"kaggle_k{k}", git_sha=sha, solutions=solutions))
        held_v = verifier.grade_heldout(EvalRequest(node_id=f"kaggle_k{k}", git_sha=sha, solutions=solutions))
        dev_scores.append(dev_v.aggregate_score)
        heldout_scores.append(held_v.aggregate_score)
        if held_v.regression_detected:
            regressions += 1
        for d in dev_v.details:
            task_pass_matrix.setdefault(d.task_id, []).append(d.passed)

    num_tasks = max(1, len(task_pass_matrix))
    pass_at_1 = sum(1 for passes in task_pass_matrix.values() if passes and passes[0]) / num_tasks
    pass_all_k = sum(1 for passes in task_pass_matrix.values() if passes and all(passes)) / num_tasks
    held_mean = sum(heldout_scores) / len(heldout_scores) if heldout_scores else 0.0
    held_min = min(heldout_scores) if heldout_scores else 0.0

    gate = "pass" if (regressions == 0 and held_min > 0.0) else "fail"
    tree_path = repo_root / "ledger" / "tree.jsonl"
    dream_policy: DreamPolicyResult | None = None
    if tree_path.exists() and len([l for l in tree_path.read_text(encoding="utf-8").splitlines() if l.strip()]) >= 2:
        cfg = load_stack_config(repo_root)
        dream_cfg = cfg.get("dream_rsi", {})
        dream_policy = replay_tree_offline(
            tree_path=tree_path,
            candidate_cs=dream_cfg.get("candidate_exploration_cs"),
            candidate_min_gains=dream_cfg.get("candidate_min_dev_gains"),
            output_path=repo_root / "ledger" / "reports" / "dream_policy.json",
        )

    report = BatchRegressionReport(
        git_sha=sha,
        model_id=model_id,
        rollouts_k=rollouts_k,
        dev_pass_at_1=round(pass_at_1, 6),
        dev_pass_all_k=round(pass_all_k, 6),
        heldout_mean_score=round(held_mean, 6),
        heldout_min_score=round(held_min, 6),
        non_regression_gate=gate,
        skill_consolidation=consolidation,
        dream_policy=dream_policy,
    )

    report_path = repo_root / "ledger" / "reports" / f"regression_{sha[:12]}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle batch k-rollout regression & skill consolidation")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--local-dry-run", action="store_true")
    parser.add_argument("--heldout-dir", type=Path, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    cfg = load_stack_config(repo_root)
    model_cfg = cfg["model"]
    kaggle_cfg = cfg["kaggle"]

    llm_client = OpenAICompatClient(
        model_id=model_cfg["id"],
        base_url=os.environ.get("LLM_BASE_URL", model_cfg["base_url"]),
        temperature=float(model_cfg.get("temperature", 0.2)),
        max_tokens=int(model_cfg.get("max_completion_tokens", 2048)),
    )
    if args.local_dry_run:
        verifier: VerifierClient = LocalSandboxVerifier(
            dev_dir=repo_root / "tasks" / "public_dev",
            heldout_dir=args.heldout_dir or (repo_root / "private_hidden_template"),
        )
    else:
        verifier = ModalVerifierClient()

    report = run_batch_regression(
        repo_root=repo_root,
        verifier=verifier,
        llm_client=llm_client,
        rollouts_k=int(kaggle_cfg.get("rollouts_k", 3)),
        model_id=model_cfg["id"],
        stale_retire_threshold=int(kaggle_cfg.get("stale_retire_threshold", 3)),
    )
    print(json.dumps(report.model_dump(), indent=2))


if __name__ == "__main__":
    main()
