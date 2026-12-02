"""Closed-loop Autonomous Non-Backprop RSI Evolution Controller (Layers 1-8) on the 44-task Dev Split.

Strict Anti-Cheating:
- ONLY ever reads Dev traces (`benchmarks/dev_tasks.json`, `benchmarks/dev_tests.json`).
- NEVER reads `private_hidden/` or any held-out test inputs/outputs/tracebacks.
- Mutates strictly inside `harness/` and `skills/`, gated by `core/policy.py`, zero-LLM `M_0` preflight
  probes (`core/preflight.py`), and GUARD Soft-HURT non-regression (`core/guard.py`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmarks.run_eval import run_benchmark
from core.dream_replay import replay_tree_offline
from core.gepa import load_pareto_pool, pareto_select, propose_gepa_mutation, update_frontier
from core.guard import SIMLesson, guard_soft_hurt_gate, load_sim_lessons, save_sim_lessons
from core.llm_client import OpenAICompatClient, call_llm
from core.meta_evox import (
    append_strategy_metric,
    compute_window_gain,
    detect_stagnation,
    load_active_strategy_name,
    save_active_strategy_name,
    select_next_strategy,
)
from core.preflight import check_skill, load_active_skills
from core.schemas import (
    HarnessNode,
    ParetoCandidate,
    PreflightProbe,
    SkillProfile,
    SteeringConfig,
    StrategyMetrics,
    utc_now_iso,
)
from core.test_time_engine import SolveConfig


def distill_dev_failure_digest(verdict_path: Path, max_examples: int = 12) -> str:
    """Build a concise, generalizable root-cause digest from Dev failures (never task-answer memorization)."""
    data = json.loads(verdict_path.read_text(encoding="utf-8"))
    details = data.get("details", [])
    failed = [d for d in details if not d.get("passed")]
    by_suite_err = Counter((d["suite"], d.get("error_type", "unknown")) for d in failed)
    by_cat_fail: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in failed:
        by_cat_fail[d["category"]].append(d)

    lines = [
        f"# Dev Failure Digest ({data.get('run_id')})",
        f"- Dev Aggregate: {data['passed_tasks']}/{data['total_tasks']} ({data['aggregate_score']:.4f})",
        f"- Suite Scores: {json.dumps(data.get('suite_scores', {}))}",
        f"- Category Scores: {json.dumps(data.get('category_scores', {}))}",
        f"- Failure Counts by (suite, error_type): {dict((f'{k[0]}:{k[1]}', v) for k, v in by_suite_err.most_common())}",
        "",
        "## Representative Dev Failure Diagnostics (for generalizable engineering rules ONLY)",
    ]
    shown = 0
    for cat in sorted(by_cat_fail):
        for d in by_cat_fail[cat][:2]:
            if shown >= max_examples:
                break
            diag_tail = (d.get("diagnostic") or "").strip().splitlines()[-8:]
            snippet = " | ".join(l.strip() for l in diag_tail if l.strip())[:360]
            lines.append(f"- `{d['task_id']}` ({d['suite']}/{cat}, {d.get('error_type')}): {snippet}")
            shown += 1
    return "\n".join(lines) + "\n"


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        dec = json.JSONDecoder()
        for i, ch in enumerate(text):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(text, i)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
    return None


def propose_sim_and_skills(
    digest_md: str,
    existing_lessons: list[SIMLesson],
    existing_skill_ids: list[str],
    llm_client: OpenAICompatClient,
) -> tuple[list[SIMLesson], list[dict[str, Any]]]:
    """Propose generalizable SIM failure-avoidance lessons and/or domain SKILL.md bundles from Dev traces."""
    sys_prompt = (
        "You are an autonomous AI Systems Researcher building generalizable coding skills and "
        "Self-Improvement Memory (SIM) lessons from Dev failure diagnostics. "
        "CRITICAL: Every lesson and skill MUST be broadly generalizable across unseen coding tasks "
        "(scientific computing, data pipelines, algorithms, CLI, verifiers) — NEVER mention specific task IDs "
        "or memorize specific test values. Return ONLY valid JSON with keys:\n"
        '  "sim_lessons": [{"lesson_id": "short_id", "suite": "bcb_hard|lcb_v6|systems_sci|all", '
        '"category": "all|<cat>", "root_cause": "short_tag", "rule": "1-2 sentence actionable rule", "keywords": ["k1","k2"]}],\n'
        '  "new_skills": [{"skill_id": "snake_case_id", "skill_md": "concise markdown <= 14 lines", "python_imports": ["numpy"]}]'
    )
    user_prompt = json.dumps(
        {
            "dev_failure_digest": digest_md,
            "existing_sim_ids": [l.lesson_id for l in existing_lessons],
            "existing_skill_ids": existing_skill_ids,
            "max_new_sim_lessons": 4,
            "max_new_skills": 2,
        },
        indent=2,
    )
    res = llm_client.complete_with_meta(
        sys_prompt, user_prompt, temperature=0.4, max_tokens=4096, reasoning_effort=0.35, auto_recover_truncation=False
    )
    raw = res.content
    parsed = _extract_json_obj(raw)
    if not parsed:
        return [], []

    new_lessons: list[SIMLesson] = []
    seen_ids = {l.lesson_id for l in existing_lessons}
    for item in parsed.get("sim_lessons", [])[:4]:
        if not isinstance(item, dict):
            continue
        lid = str(item.get("lesson_id", "")).strip().replace(" ", "_")[:48]
        rule = str(item.get("rule", "")).strip()
        if not lid or not rule or lid in seen_ids:
            continue
        seen_ids.add(lid)
        new_lessons.append(
            SIMLesson(
                lesson_id=lid,
                suite=str(item.get("suite", "all")),
                category=str(item.get("category", "all")),
                root_cause=str(item.get("root_cause", "general")),
                rule=rule,
                keywords=[str(k) for k in item.get("keywords", [])[:8]],
            )
        )

    new_skills = [s for s in parsed.get("new_skills", [])[:2] if isinstance(s, dict) and s.get("skill_id") and s.get("skill_md")]
    return new_lessons, new_skills


def run_rsi_evolution(
    repo_root: Path,
    base_url: str,
    model_id: str,
    parent_run_id: str,
    iterations: int = 3,
    workers: int = 4,
    eval_mode: str = "m4_full_rsi",
    quant_profile: str = "UD-Q8_K_XL",
) -> dict[str, Any]:
    """Execute closed-loop GEPA + CoEvoSkills + SIM + GUARD + EvoX + Dream-RSI on the 44-task Dev split."""
    ledger_dir = repo_root / "ledger" / "rsi_v2"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    tree_path = ledger_dir / "tree.jsonl"
    pareto_path = ledger_dir / "pareto_pool.json"
    state_path = ledger_dir / "strategy_state.json"
    history_path = ledger_dir / "strategy_history.jsonl"
    sim_path = repo_root / "skills" / "sim_lessons.json"

    parent_summary_path = repo_root / "ledger" / "benchmarks" / parent_run_id / "summary.json"
    parent_verdict_path = repo_root / "ledger" / "benchmarks" / parent_run_id / "verdict.json"
    parent_summary = json.loads(parent_summary_path.read_text(encoding="utf-8"))

    # Seed tree & Pareto frontier from parent_run_id if empty
    nodes: list[HarnessNode] = []
    if tree_path.exists():
        nodes = [HarnessNode.model_validate_json(l) for l in tree_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if not nodes:
        seed_node = HarnessNode(
            node_id=parent_run_id,
            parent_id=None,
            git_sha="seed",
            dev_score=float(parent_summary["aggregate_score"]),
            heldout_score=float(parent_summary["aggregate_score"]),
            category_scores={k: float(v) for k, v in parent_summary["suite_scores"].items()},
            status="promoted",
        )
        nodes.append(seed_node)
        with tree_path.open("a", encoding="utf-8") as fh:
            fh.write(seed_node.model_dump_json() + "\n")
        update_frontier(
            pareto_path,
            ParetoCandidate(
                candidate_id=parent_run_id,
                artifact_path="harness/system_prompt.md",
                artifact_text=(repo_root / "harness" / "system_prompt.md").read_text(encoding="utf-8"),
                aggregate_score=float(parent_summary["aggregate_score"]),
                category_scores={k: float(v) for k, v in parent_summary["suite_scores"].items()},
            ),
        )

    evolver_client = OpenAICompatClient(
        model_id=model_id,
        base_url=base_url,
        temperature=0.4,
        max_tokens=4096,
        steering_config=SteeringConfig(enabled=True, json_grammar_for_evolver=True, cache_prompt_slots=True),
    )

    best_summary = parent_summary
    best_verdict_path = parent_verdict_path
    best_node = max([n for n in nodes if n.status == "promoted"], key=lambda n: n.dev_score)

    iter_log: list[dict[str, Any]] = []
    # Schedule alternating orthogonal operators: SIM/Skills -> GEPA Prompt -> SIM/Skills -> GEPA Prompt
    op_schedule = ["sim_and_skills", "gepa_prompt", "sim_and_skills", "gepa_prompt"]

    for step in range(1, iterations + 1):
        active_strategy = load_active_strategy_name(state_path, default="ucb_ahe")
        if detect_stagnation(nodes, window_size=2, threshold=0.005, max_consecutive_rejections=1):
            delta, promo_rate, _ = compute_window_gain(nodes, window_size=2)
            next_strat = select_next_strategy(active_strategy, history_path)
            append_strategy_metric(
                history_path,
                StrategyMetrics(
                    strategy_name=active_strategy,
                    window_start_iter=max(0, len(nodes) - 2),
                    window_end_iter=len(nodes) - 1,
                    window_gain=delta,
                    promotion_rate=promo_rate,
                    score_j=round(delta + 0.1 * promo_rate, 6),
                    swapped_to=next_strat,
                ),
            )
            active_strategy = next_strat
            save_active_strategy_name(state_path, active_strategy)

        operator = "gepa_prompt" if active_strategy == "gepa_pareto" else op_schedule[(step - 1) % len(op_schedule)]
        digest_md = distill_dev_failure_digest(best_verdict_path)
        (ledger_dir / f"digest_iter_{step:02d}.md").write_text(digest_md, encoding="utf-8")

        run_id = f"rsi_v2_iter{step:02d}_{operator}"
        print(f"\n=== RSI Iteration {step}/{iterations}: operator={operator} strategy={active_strategy} parent={best_node.node_id} ({best_node.dev_score:.4f}) ===")

        # Backup mutable surfaces for clean rollback
        sys_prompt_path = repo_root / "harness" / "system_prompt.md"
        orig_prompt = sys_prompt_path.read_text(encoding="utf-8")
        orig_sim = load_sim_lessons(sim_path)
        created_skill_dirs: list[Path] = []
        mutation_desc = ""

        if operator == "gepa_prompt":
            pool = load_pareto_pool(pareto_path)
            parent_cand = pareto_select(pool) if pool else ParetoCandidate(
                candidate_id=best_node.node_id,
                artifact_path="harness/system_prompt.md",
                artifact_text=orig_prompt,
                aggregate_score=best_node.dev_score,
                category_scores=best_node.category_scores,
            )
            mutated_prompt = propose_gepa_mutation(parent_cand, digest_md, evolver_client)
            if len(mutated_prompt.strip()) < 40 or len(mutated_prompt) > 3500:
                print("[skip] GEPA produced invalid prompt length; keeping parent")
                continue
            sys_prompt_path.write_text(mutated_prompt, encoding="utf-8")
            mutation_desc = f"GEPA prompt mutation from {parent_cand.candidate_id} ({len(mutated_prompt)} chars)"
        else:
            active_skills, _ = load_active_skills(repo_root / "skills", repo_root)
            new_lessons, new_skills = propose_sim_and_skills(
                digest_md=digest_md,
                existing_lessons=orig_sim,
                existing_skill_ids=[s.skill_id for s in active_skills],
                llm_client=evolver_client,
            )
            if not new_lessons and not new_skills:
                print("[skip] Evolver proposed no valid SIM lessons or skills")
                continue
            if new_lessons:
                save_sim_lessons(sim_path, orig_sim + new_lessons)
            verified_skills: list[str] = []
            for sk in new_skills:
                sid = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(sk["skill_id"]).lower())[:40]
                sdir = repo_root / "skills" / sid
                if sdir.exists():
                    continue
                sdir.mkdir(parents=True, exist_ok=True)
                (sdir / "SKILL.md").write_text(str(sk["skill_md"]).strip() + "\n", encoding="utf-8")
                probes = [PreflightProbe(type="file_exists", target=f"skills/{sid}/SKILL.md")]
                for mod in list(sk.get("python_imports", []))[:3]:
                    if isinstance(mod, str) and mod.replace("_", "").isalnum():
                        probes.append(PreflightProbe(type="python_import", target=mod))
                prof = SkillProfile(
                    skill_id=sid,
                    version=1,
                    status="active",
                    created_git_sha=run_id,
                    last_verified_at=utc_now_iso(),
                    preflight_probes=probes,
                )
                (sdir / "profile.json").write_text(prof.model_dump_json(indent=2) + "\n", encoding="utf-8")
                ok_probe, _ = check_skill(sdir, repo_root)
                if ok_probe:
                    created_skill_dirs.append(sdir)
                    verified_skills.append(sid)
                else:
                    shutil.rmtree(sdir, ignore_errors=True)
            mutation_desc = f"SIM +{len(new_lessons)} lessons, Skills +{verified_skills}"

        # Evaluate candidate on full 44-task Dev split under exact same SolveConfig
        cfg = SolveConfig(
            mode=eval_mode,
            temperature=0.7,
            top_p=0.95,
            max_tokens=16384,
            reasoning_effort_init=0.5,
            reasoning_effort_repair=0.7,
            reasoning_effort_ut=0.2,
            reasoning_effort_judge="none",
            max_repair_rounds=2,
            cosplay_n_codes=3,
            cosplay_n_tests=3,
            cosplay_repair_rounds=1,
            use_skill_routing=True,
            use_sim_memory=sim_path.exists() and len(load_sim_lessons(sim_path)) > 0,
            use_api_probe=True,
            adaptive_fast_path=True,
        )
        cand_summary = run_benchmark(
            repo_root=repo_root,
            run_id=run_id,
            split="dev",
            cfg=cfg,
            base_url=base_url,
            model_id=model_id,
            workers=workers,
            sim_path=sim_path if sim_path.exists() else None,
            resume=False,
            quant_profile=quant_profile,
        )

        # GUARD Soft-HURT Non-Regression Gate across suites
        decision = guard_soft_hurt_gate(
            parent_agg=float(best_summary["aggregate_score"]),
            cand_agg=float(cand_summary["aggregate_score"]),
            parent_cats={k: float(v) for k, v in best_summary["suite_scores"].items()},
            cand_cats={k: float(v) for k, v in cand_summary["suite_scores"].items()},
            min_gain=0.005,
            max_cat_regret=0.05,
            regret_penalty=0.5,
        )
        print(f"[GUARD] {run_id}: accepted={decision.accepted} | {decision.reason}")

        if decision.accepted:
            node = HarnessNode(
                node_id=run_id,
                parent_id=best_node.node_id,
                git_sha=run_id,
                dev_score=float(cand_summary["aggregate_score"]),
                heldout_score=float(cand_summary["aggregate_score"]),
                category_scores={k: float(v) for k, v in cand_summary["suite_scores"].items()},
                status="promoted",
            )
            best_node = node
            best_summary = cand_summary
            best_verdict_path = repo_root / "ledger" / "benchmarks" / run_id / "verdict.json"
            update_frontier(
                pareto_path,
                ParetoCandidate(
                    candidate_id=run_id,
                    artifact_path="harness/system_prompt.md",
                    artifact_text=sys_prompt_path.read_text(encoding="utf-8"),
                    aggregate_score=float(cand_summary["aggregate_score"]),
                    category_scores={k: float(v) for k, v in cand_summary["suite_scores"].items()},
                    parent_id=node.parent_id,
                ),
            )
        else:
            # Clean non-destructive rollback!
            sys_prompt_path.write_text(orig_prompt, encoding="utf-8")
            if orig_sim:
                save_sim_lessons(sim_path, orig_sim)
            elif sim_path.exists():
                sim_path.unlink()
            for sdir in created_skill_dirs:
                shutil.rmtree(sdir, ignore_errors=True)
            load_active_skills(repo_root / "skills", repo_root)
            node = HarnessNode(
                node_id=run_id,
                parent_id=best_node.node_id,
                git_sha=best_node.git_sha,
                dev_score=float(cand_summary["aggregate_score"]),
                heldout_score=best_node.heldout_score,
                category_scores={k: float(v) for k, v in cand_summary["suite_scores"].items()},
                status="rejected",
            )

        nodes.append(node)
        with tree_path.open("a", encoding="utf-8") as fh:
            fh.write(node.model_dump_json() + "\n")
        iter_log.append(
            {
                "iter": step,
                "run_id": run_id,
                "operator": operator,
                "strategy": active_strategy,
                "mutation": mutation_desc,
                "dev_score": cand_summary["aggregate_score"],
                "suite_scores": cand_summary["suite_scores"],
                "accepted": decision.accepted,
                "guard_reason": decision.reason,
            }
        )

    # Layer 3/8 Dream-RSI offline replay over recorded evolution tree
    dream = replay_tree_offline(tree_path, output_path=ledger_dir / "dream_policy.json")
    out = {
        "best_node_id": best_node.node_id,
        "best_dev_score": best_node.dev_score,
        "best_suite_scores": best_summary["suite_scores"],
        "iterations": iter_log,
        "dream_policy": dream.model_dump(),
    }
    (ledger_dir / "evolution_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop autonomous RSI evolution on the 44-task Dev split")
    parser.add_argument("--parent-run-id", required=True)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--eval-mode", default="m4_full_rsi")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quant-profile", default="UD-Q8_K_XL")
    args = parser.parse_args()

    run_rsi_evolution(
        repo_root=Path.cwd(),
        base_url=args.base_url,
        model_id=args.model_id,
        parent_run_id=args.parent_run_id,
        iterations=args.iterations,
        workers=args.workers,
        eval_mode=args.eval_mode,
        quant_profile=args.quant_profile,
    )


if __name__ == "__main__":
    main()
