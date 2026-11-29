"""AIDE² + AHE + Stale-Skills + Tether closed-loop outer experiment controller."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from core.debugger import distill_traces, identify_ineffective_files
from core.git_ops import GitOps, append_rejection_ledger, compute_edit_hash, load_rejection_hashes
from core.llm_client import LLMClient, OpenAICompatClient
from core.modal_client import LocalSandboxVerifier, ModalVerifierClient, VerifierClient
from core.policy import audit_python_source, load_mutable_rules, validate_changed_paths
from core.preflight import load_active_skills
from core.schemas import (
    ChangeManifest,
    EditSpec,
    EvalRequest,
    EvalVerdict,
    HarnessNode,
    RejectionEntry,
    SkillBundle,
)


def load_stack_config(repo_root: Path) -> dict[str, Any]:
    return yaml.safe_load((repo_root / "config" / "stack.yaml").read_text(encoding="utf-8"))


def load_tree_nodes(tree_path: Path) -> list[HarnessNode]:
    if not tree_path.exists():
        return []
    nodes: list[HarnessNode] = []
    for line in tree_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            nodes.append(HarnessNode.model_validate_json(line))
    return nodes


def append_tree_node(tree_path: Path, node: HarnessNode) -> None:
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    with tree_path.open("a", encoding="utf-8") as fh:
        fh.write(node.model_dump_json() + "\n")


def select_parent(nodes: list[HarnessNode], exploration_c: float = 0.15) -> HarnessNode:
    """AIDE² UCB-weighted parent selection over promoted nodes."""
    promoted = [n for n in nodes if n.status == "promoted"]
    if not promoted:
        raise ValueError("No promoted HarnessNode available to select as parent")
    total_visits = sum(max(1, n.visits) for n in promoted)

    def ucb(node: HarnessNode) -> float:
        return node.heldout_score + exploration_c * math.sqrt(math.log(total_visits + 1) / max(1, node.visits))

    return max(promoted, key=ucb)


def _load_harness_planner(repo_root: Path) -> ModuleType:
    """Load harness/tool_wrappers.py and harness/planner.py dynamically from repo_root."""
    wrappers_path = repo_root / "harness" / "tool_wrappers.py"
    planner_path = repo_root / "harness" / "planner.py"

    harness_pkg = ModuleType("harness")
    harness_pkg.__path__ = [str(repo_root / "harness")]
    sys.modules["harness"] = harness_pkg

    w_spec = importlib.util.spec_from_file_location("harness.tool_wrappers", wrappers_path)
    if w_spec is None or w_spec.loader is None:
        raise ImportError(f"Cannot load {wrappers_path}")
    w_mod = importlib.util.module_from_spec(w_spec)
    sys.modules["harness.tool_wrappers"] = w_mod
    w_spec.loader.exec_module(w_mod)

    p_spec = importlib.util.spec_from_file_location("harness.planner", planner_path)
    if p_spec is None or p_spec.loader is None:
        raise ImportError(f"Cannot load {planner_path}")
    p_mod = importlib.util.module_from_spec(p_spec)
    sys.modules["harness.planner"] = p_mod
    p_spec.loader.exec_module(p_mod)
    return p_mod


def _load_public_tasks(repo_root: Path) -> list[dict[str, Any]]:
    manifest_path = repo_root / "tasks" / "public_dev" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(data.get("tasks", []))


def run_harness_on_dev(
    repo_root: Path,
    active_skills: list[SkillBundle],
    llm_client: LLMClient,
) -> tuple[dict[str, str], list[str]]:
    """Run the current mutable harness against all public_dev tasks."""
    planner = _load_harness_planner(repo_root)
    system_prompt = (repo_root / "harness" / "system_prompt.md").read_text(encoding="utf-8")
    tasks = _load_public_tasks(repo_root)

    solutions: dict[str, str] = {}
    audit_violations: list[str] = []
    for task in tasks:
        task_id = task["task_id"]
        prompt_text = (repo_root / task["prompt_path"]).read_text(encoding="utf-8")
        starter_code = (repo_root / task["starter_path"]).read_text(encoding="utf-8")
        code = planner.solve_task(
            task_id=task_id,
            task_prompt=prompt_text,
            starter_code=starter_code,
            system_prompt=system_prompt,
            active_skills=active_skills,
            llm_client=llm_client,
        )
        audit = audit_python_source(code, filename=f"{task_id}.py")
        if not audit.passed:
            audit_violations.extend(audit.violations)
        solutions[task_id] = code

    return solutions, audit_violations


def _parse_json_block(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if "```json" in text:
        candidate = text.split("```json", 1)[1].split("```", 1)[0].strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    elif "```" in text:
        candidate = text.split("```", 1)[1].split("```", 1)[0].strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(text)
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
        raise


def _propose_harness_edits(
    repo_root: Path,
    llm_client: LLMClient,
    overview_md: str,
    rejection_hashes: set[str],
    max_edits: int,
) -> tuple[str, list[tuple[EditSpec, str]]]:
    evolver_prompt = (repo_root / "harness" / "evolver_prompt.md").read_text(encoding="utf-8")
    harness_files = {}
    for p in sorted((repo_root / "harness").glob("*")):
        if p.is_file():
            harness_files[f"harness/{p.name}"] = p.read_text(encoding="utf-8")

    user_msg = json.dumps(
        {
            "overview_md": overview_md,
            "rejected_hashes": sorted(rejection_hashes)[-20:],
            "max_edits": max_edits,
            "current_harness_files": harness_files,
        },
        indent=2,
    )
    raw = llm_client.complete(evolver_prompt, user_msg)
    try:
        proposal = _parse_json_block(raw)
    except json.JSONDecodeError:
        raw2 = llm_client.complete(
            evolver_prompt + "\n\nCRITICAL: Output ONLY a single valid JSON object. No markdown prose, no thinking.",
            user_msg,
        )
        try:
            proposal = _parse_json_block(raw2)
        except json.JSONDecodeError:
            return "invalid_json_proposal", []
    root_cause_tag = str(proposal.get("root_cause_tag", "unspecified"))
    edits: list[tuple[EditSpec, str]] = []
    for item in proposal.get("edits", [])[:max_edits]:
        spec = EditSpec(
            file_path=item["file_path"],
            intent=item["intent"],
            falsifiable_prediction=item["falsifiable_prediction"],
            target_tasks=list(item.get("target_tasks", [])),
        )
        edits.append((spec, str(item["new_content"])))
    return root_cause_tag, edits


def _record_rejection(
    ledger_path: Path,
    node_id: str,
    parent_id: str | None,
    root_cause_tag: str,
    file_paths: list[str],
    reason: str,
) -> None:
    edit_hash = compute_edit_hash(root_cause_tag, file_paths, reason)
    append_rejection_ledger(
        ledger_path,
        RejectionEntry(
            edit_hash=edit_hash,
            node_id=node_id,
            parent_node_id=parent_id,
            root_cause_tag=root_cause_tag,
            file_paths=file_paths,
            reason=reason,
        ),
    )


def seed_baseline_if_empty(
    repo_root: Path,
    verifier: VerifierClient,
    llm_client: LLMClient,
    git_ops: GitOps,
) -> HarnessNode:
    """Evaluate and record node_0000 baseline if ledger/tree.jsonl is empty."""
    tree_path = repo_root / "ledger" / "tree.jsonl"
    existing = load_tree_nodes(tree_path)
    if existing:
        return existing[-1]

    active_skills, _ = load_active_skills(repo_root / "skills", repo_root)
    solutions, _ = run_harness_on_dev(repo_root, active_skills, llm_client)
    sha = git_ops.current_sha()

    dev_verdict = verifier.eval_dev(EvalRequest(node_id="node_0000", git_sha=sha, solutions=solutions))
    heldout_verdict = verifier.grade_heldout(EvalRequest(node_id="node_0000", git_sha=sha, solutions=solutions))

    distill_traces(dev_verdict, repo_root / "ledger" / "traces")
    node = HarnessNode(
        node_id="node_0000",
        parent_id=None,
        git_sha=sha,
        dev_score=dev_verdict.aggregate_score,
        heldout_score=heldout_verdict.aggregate_score,
        category_scores=heldout_verdict.category_scores,
        heldout_hmac=heldout_verdict.hmac_sha256,
        status="promoted",
    )
    append_tree_node(tree_path, node)
    git_ops.commit_all("rsi(node_0000): seed baseline")
    return node


def _abort_candidate_to_base(
    git_ops: GitOps,
    base_branch: str,
    parent_sha: str,
    repo_root: Path,
    iter_id: int,
    manifest: ChangeManifest,
    rejection_path: Path,
    node_id: str,
    parent_node_id: str,
    root_cause_tag: str,
    file_paths: list[str],
    reason: str,
    dev_score: float,
    heldout_score: float,
    category_scores: dict[str, float],
    heldout_hmac: str,
    tree_path: Path,
) -> HarnessNode:
    git_ops.checkout_paths(base_branch, ["harness", "skills"])
    git_ops.clean_paths(["harness", "skills"])
    git_ops.checkout(base_branch)
    manifest.outcome = "full_rollback"
    manifest.rolled_back_files = file_paths
    _write_manifest(repo_root, iter_id, manifest)
    _record_rejection(rejection_path, node_id, parent_node_id, root_cause_tag, file_paths, reason)
    rejected = HarnessNode(
        node_id=node_id,
        parent_id=parent_node_id,
        git_sha=parent_sha,
        manifest_path=f"ledger/manifests/iter_{iter_id:04d}.json",
        dev_score=dev_score,
        heldout_score=heldout_score,
        category_scores=category_scores,
        heldout_hmac=heldout_hmac,
        status="rejected",
    )
    append_tree_node(tree_path, rejected)
    git_ops.commit_all(f"rsi({node_id}): record rejected manifest")
    return rejected


def run_iteration(
    iter_id: int,
    repo_root: Path,
    verifier: VerifierClient,
    llm_client: LLMClient,
    config: dict[str, Any],
) -> HarnessNode:
    """Execute one full AIDE² + AHE + Stale-Skills + Tether iteration."""
    git_ops = GitOps(repo_root)
    rules = load_mutable_rules(repo_root / "config" / "mutable_paths.yaml")
    tree_path = repo_root / "ledger" / "tree.jsonl"
    rejection_path = repo_root / "ledger" / "rejection_ledger.jsonl"

    nodes = load_tree_nodes(tree_path)
    if not nodes:
        seed_baseline_if_empty(repo_root, verifier, llm_client, git_ops)
        nodes = load_tree_nodes(tree_path)

    parent = select_parent(nodes, exploration_c=float(config["loop"].get("exploration_c", 0.15)))
    node_id = f"node_{iter_id:04d}"
    base_branch = git_ops.current_branch()

    candidate_branch = f"exp/{node_id}"
    git_ops.create_branch(candidate_branch, base_branch)
    git_ops.checkout_paths(parent.git_sha, ["harness", "skills"])
    git_ops.clean_paths(["harness", "skills"])

    active_skills, _ = load_active_skills(repo_root / "skills", repo_root)
    parent_solutions, _ = run_harness_on_dev(repo_root, active_skills, llm_client)
    parent_dev = verifier.eval_dev(
        EvalRequest(node_id=parent.node_id, git_sha=parent.git_sha, solutions=parent_solutions)
    )
    overview_path = distill_traces(parent_dev, repo_root / "ledger" / "traces")
    overview_md = overview_path.read_text(encoding="utf-8")

    rejection_hashes = load_rejection_hashes(rejection_path)
    root_cause_tag, proposed_edits = _propose_harness_edits(
        repo_root=repo_root,
        llm_client=llm_client,
        overview_md=overview_md,
        rejection_hashes=rejection_hashes,
        max_edits=int(config["loop"].get("max_edits_per_iter", 3)),
    )

    manifest = ChangeManifest(
        iter_id=iter_id,
        node_id=node_id,
        parent_node_id=parent.node_id,
        base_git_sha=parent.git_sha,
        root_cause_tag=root_cause_tag,
        edits=[spec for spec, _ in proposed_edits],
    )

    proposed_paths = [spec.file_path for spec, _ in proposed_edits]
    path_audit = validate_changed_paths(proposed_paths, rules)
    if not proposed_edits or not path_audit.passed:
        reason = "no edits proposed" if not proposed_edits else "; ".join(path_audit.violations)
        return _abort_candidate_to_base(
            git_ops=git_ops,
            base_branch=base_branch,
            parent_sha=parent.git_sha,
            repo_root=repo_root,
            iter_id=iter_id,
            manifest=manifest,
            rejection_path=rejection_path,
            node_id=node_id,
            parent_node_id=parent.node_id,
            root_cause_tag=root_cause_tag,
            file_paths=proposed_paths,
            reason=reason,
            dev_score=parent_dev.aggregate_score,
            heldout_score=parent.heldout_score,
            category_scores=parent.category_scores,
            heldout_hmac="",
            tree_path=tree_path,
        )

    for spec, new_content in proposed_edits:
        target = repo_root / spec.file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_content, encoding="utf-8")

    actual_changed = [
        p for p in git_ops.changed_files("HEAD")
        if not p.startswith("ledger/") and not p.startswith("skills/index.json")
    ]
    if not actual_changed:
        actual_changed = proposed_paths
    actual_audit = validate_changed_paths(actual_changed, rules)
    if not actual_audit.passed:
        return _abort_candidate_to_base(
            git_ops=git_ops,
            base_branch=base_branch,
            parent_sha=parent.git_sha,
            repo_root=repo_root,
            iter_id=iter_id,
            manifest=manifest,
            rejection_path=rejection_path,
            node_id=node_id,
            parent_node_id=parent.node_id,
            root_cause_tag=root_cause_tag,
            file_paths=actual_changed,
            reason="; ".join(actual_audit.violations),
            dev_score=parent_dev.aggregate_score,
            heldout_score=parent.heldout_score,
            category_scores=parent.category_scores,
            heldout_hmac="",
            tree_path=tree_path,
        )

    cand_solutions, code_violations = run_harness_on_dev(repo_root, active_skills, llm_client)
    if code_violations:
        return _abort_candidate_to_base(
            git_ops=git_ops,
            base_branch=base_branch,
            parent_sha=parent.git_sha,
            repo_root=repo_root,
            iter_id=iter_id,
            manifest=manifest,
            rejection_path=rejection_path,
            node_id=node_id,
            parent_node_id=parent.node_id,
            root_cause_tag=root_cause_tag,
            file_paths=actual_changed,
            reason="; ".join(code_violations),
            dev_score=parent_dev.aggregate_score,
            heldout_score=parent.heldout_score,
            category_scores=parent.category_scores,
            heldout_hmac="",
            tree_path=tree_path,
        )

    cand_dev = verifier.eval_dev(
        EvalRequest(
            node_id=node_id,
            parent_node_id=parent.node_id,
            git_sha=parent.git_sha,
            solutions=cand_solutions,
            parent_category_scores=parent_dev.category_scores,
            parent_aggregate_score=parent_dev.aggregate_score,
        )
    )

    parent_pass_map = {d.task_id: d.passed for d in parent_dev.details}
    cand_pass_map = {d.task_id: d.passed for d in cand_dev.details}
    ineffective_files = identify_ineffective_files(manifest, parent_pass_map, cand_pass_map)

    if ineffective_files:
        git_ops.rollback_files(ineffective_files, base_ref=parent.git_sha)
        manifest.rolled_back_files = ineffective_files
        remaining_edits = [e for e in manifest.edits if e.file_path not in ineffective_files]
        if not remaining_edits:
            return _abort_candidate_to_base(
                git_ops=git_ops,
                base_branch=base_branch,
                parent_sha=parent.git_sha,
                repo_root=repo_root,
                iter_id=iter_id,
                manifest=manifest,
                rejection_path=rejection_path,
                node_id=node_id,
                parent_node_id=parent.node_id,
                root_cause_tag=root_cause_tag,
                file_paths=ineffective_files,
                reason="All edited files failed falsifiable prediction on target tasks",
                dev_score=cand_dev.aggregate_score,
                heldout_score=parent.heldout_score,
                category_scores=parent.category_scores,
                heldout_hmac="",
                tree_path=tree_path,
            )
        manifest.outcome = "partial_rollback"
        cand_solutions, _ = run_harness_on_dev(repo_root, active_skills, llm_client)
        cand_dev = verifier.eval_dev(
            EvalRequest(
                node_id=node_id,
                parent_node_id=parent.node_id,
                git_sha=parent.git_sha,
                solutions=cand_solutions,
                parent_category_scores=parent_dev.category_scores,
                parent_aggregate_score=parent_dev.aggregate_score,
            )
        )

    min_dev_gain = float(config["loop"].get("min_dev_gain_for_heldout", 0.01))
    if cand_dev.aggregate_score < parent_dev.aggregate_score + min_dev_gain:
        return _abort_candidate_to_base(
            git_ops=git_ops,
            base_branch=base_branch,
            parent_sha=parent.git_sha,
            repo_root=repo_root,
            iter_id=iter_id,
            manifest=manifest,
            rejection_path=rejection_path,
            node_id=node_id,
            parent_node_id=parent.node_id,
            root_cause_tag=root_cause_tag,
            file_paths=actual_changed,
            reason=f"Dev score {cand_dev.aggregate_score:.4f} did not exceed parent {parent_dev.aggregate_score:.4f} + {min_dev_gain}",
            dev_score=cand_dev.aggregate_score,
            heldout_score=parent.heldout_score,
            category_scores=parent.category_scores,
            heldout_hmac="",
            tree_path=tree_path,
        )

    tol = float(config["loop"].get("non_regression_tolerance", 0.0))
    heldout_verdict = verifier.grade_heldout(
        EvalRequest(
            node_id=node_id,
            parent_node_id=parent.node_id,
            git_sha=parent.git_sha,
            solutions=cand_solutions,
            parent_category_scores=parent.category_scores,
            parent_aggregate_score=parent.heldout_score,
            non_regression_tolerance=tol,
        )
    )

    if not heldout_verdict.promotion_allowed or heldout_verdict.regression_detected:
        return _abort_candidate_to_base(
            git_ops=git_ops,
            base_branch=base_branch,
            parent_sha=parent.git_sha,
            repo_root=repo_root,
            iter_id=iter_id,
            manifest=manifest,
            rejection_path=rejection_path,
            node_id=node_id,
            parent_node_id=parent.node_id,
            root_cause_tag=root_cause_tag,
            file_paths=actual_changed,
            reason=f"Held-out gate failed (score={heldout_verdict.aggregate_score:.4f}, parent={parent.heldout_score:.4f})",
            dev_score=cand_dev.aggregate_score,
            heldout_score=heldout_verdict.aggregate_score,
            category_scores=heldout_verdict.category_scores,
            heldout_hmac=heldout_verdict.hmac_sha256,
            tree_path=tree_path,
        )

    if manifest.outcome == "pending":
        manifest.outcome = "promoted"
    cand_sha = git_ops.commit_all(f"rsi({node_id}): {root_cause_tag}")
    manifest.candidate_git_sha = cand_sha
    _write_manifest(repo_root, iter_id, manifest)
    promoted = HarnessNode(
        node_id=node_id,
        parent_id=parent.node_id,
        git_sha=cand_sha,
        manifest_path=f"ledger/manifests/iter_{iter_id:04d}.json",
        dev_score=cand_dev.aggregate_score,
        heldout_score=heldout_verdict.aggregate_score,
        category_scores=heldout_verdict.category_scores,
        heldout_hmac=heldout_verdict.hmac_sha256,
        status="promoted",
    )
    append_tree_node(tree_path, promoted)
    git_ops.commit_all(f"rsi({node_id}): record manifest and tree ledger")
    git_ops.checkout(base_branch)
    git_ops.merge_ff(candidate_branch)
    return promoted


def _write_manifest(repo_root: Path, iter_id: int, manifest: ChangeManifest) -> Path:
    path = repo_root / "ledger" / "manifests" / f"iter_{iter_id:04d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def run_loop(
    repo_root: Path,
    iterations: int,
    verifier: VerifierClient,
    llm_client: LLMClient,
) -> list[HarnessNode]:
    config = load_stack_config(repo_root)
    git_ops = GitOps(repo_root)
    seed_baseline_if_empty(repo_root, verifier, llm_client, git_ops)
    existing = load_tree_nodes(repo_root / "ledger" / "tree.jsonl")
    start_iter = len(existing)
    results: list[HarnessNode] = []
    for offset in range(iterations):
        node = run_iteration(start_iter + offset, repo_root, verifier, llm_client, config)
        results.append(node)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run funsy-rsi closed-loop outer experiment controller")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--local-dry-run", action="store_true")
    parser.add_argument("--heldout-dir", type=Path, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    config = load_stack_config(repo_root)
    model_cfg = config["model"]
    llm_client = OpenAICompatClient(
        model_id=model_cfg["id"],
        base_url=os.environ.get("LLM_BASE_URL", model_cfg["base_url"]),
        temperature=float(model_cfg.get("temperature", 0.2)),
        max_tokens=int(model_cfg.get("max_completion_tokens", 2048)),
    )
    if args.local_dry_run:
        heldout_dir = args.heldout_dir or (repo_root / "private_hidden_template")
        verifier: VerifierClient = LocalSandboxVerifier(
            dev_dir=repo_root / "tasks" / "public_dev",
            heldout_dir=heldout_dir,
        )
    else:
        verifier = ModalVerifierClient(timeout_s=float(config["modal"].get("timeout_s", 30)) + 30.0)

    nodes = run_loop(repo_root, args.iterations, verifier, llm_client)
    for node in nodes:
        print(f"{node.node_id}: status={node.status} dev={node.dev_score:.3f} heldout={node.heldout_score:.3f}")


if __name__ == "__main__":
    main()
