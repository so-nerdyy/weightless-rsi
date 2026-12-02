"""Parallel, checkpointed benchmark evaluation CLI with strict Dev/Held-Out isolation and Qualia evidence logging."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.evaluator import evaluate_solutions
from core.guard import load_sim_lessons
from core.llm_client import OpenAICompatClient
from core.preflight import load_active_skills
from core.schemas import SteeringConfig
from core.test_time_engine import SolveConfig, solve_benchmark_task

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it


def _load_split(repo_root: Path, split: str, suites: list[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if split == "dev":
        tasks = json.loads((repo_root / "benchmarks" / "dev_tasks.json").read_text(encoding="utf-8"))
        tests = json.loads((repo_root / "benchmarks" / "dev_tests.json").read_text(encoding="utf-8"))
    elif split == "heldout":
        tasks = json.loads((repo_root / "benchmarks" / "heldout_prompts.json").read_text(encoding="utf-8"))
        tests = json.loads((repo_root / "private_hidden" / "benchmarks" / "heldout_tests.json").read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unknown split: {split}")

    if suites:
        allow = set(suites)
        tasks = [t for t in tasks if t["suite"] in allow]
        tests = [t for t in tests if t["suite"] in allow]
    return tasks, tests


async def _record_qualia_table(table_name: str, row_id: str, record: dict[str, Any]) -> str:
    try:
        import qualia
        tbl = qualia.table(table_name, title="Frozen Inkling-2-Mini RSI benchmark evaluations")
        receipt = await tbl.write([record], row_ids=[row_id])
        await tbl.flush()
        return str(receipt.get("table_id") or receipt.get("claim_id") or "")
    except Exception as exc:
        print(f"[warn] qualia table logging skipped: {exc}")
        return ""


def run_benchmark(
    repo_root: Path,
    run_id: str,
    split: str,
    cfg: SolveConfig,
    base_url: str,
    model_id: str,
    workers: int = 4,
    suites: list[str] | None = None,
    system_prompt_path: Path | None = None,
    sim_path: Path | None = None,
    resume: bool = True,
    qualia_table: str = "inkling2-rsi-benchmark-results",
    quant_profile: str = "UD-Q8_K_XL",
    base_urls: list[str] | None = None,
) -> dict[str, Any]:
    tasks, tests = _load_split(repo_root, split, suites=suites)
    sp_path = system_prompt_path or (repo_root / "harness" / "system_prompt.md")
    system_prompt = sp_path.read_text(encoding="utf-8")
    active_skills, stale_skills = load_active_skills(repo_root / "skills", repo_root)
    sim_lessons = load_sim_lessons(sim_path) if (sim_path and sim_path.exists()) else []

    out_dir = repo_root / "ledger" / "benchmarks" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    sol_ckpt = out_dir / "solutions.jsonl"

    solutions: dict[str, str] = {}
    traces: dict[str, dict[str, Any]] = {}
    if resume and sol_ckpt.exists():
        for line in sol_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                solutions[rec["task_id"]] = rec["code"]
                traces[rec["task_id"]] = rec["trace"]

    pending = [t for t in tasks if t["task_id"] not in solutions]
    urls = [u.strip() for u in (base_urls or [base_url]) if u.strip()]
    clients = [
        OpenAICompatClient(
            model_id=model_id,
            base_url=u,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
            steering_config=SteeringConfig(enabled=True, cache_prompt_slots=True),
        )
        for u in urls
    ]

    t0 = time.perf_counter()
    if pending:
        task_to_client = {t["task_id"]: clients[idx % len(clients)] for idx, t in enumerate(pending)}

        def _solve_one(task: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
            code, tr = solve_benchmark_task(
                task=task,
                system_prompt=system_prompt,
                active_skills=active_skills,
                llm_client=task_to_client[task["task_id"]],
                cfg=cfg,
                sim_lessons=sim_lessons,
                slot_id=None,
            )
            return task["task_id"], code, asdict(tr)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_solve_one, t) for t in pending]
            with sol_ckpt.open("a", encoding="utf-8") as fh:
                for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=f"{run_id}[{split}]"):
                    tid, code, tr = fut.result()
                    solutions[tid] = code
                    traces[tid] = tr
                    fh.write(json.dumps({"task_id": tid, "code": code, "trace": tr}) + "\n")
                    fh.flush()

    wall_s = round(time.perf_counter() - t0, 2)
    # Cap eval subprocess concurrency so matplotlib/scipy/sklearn imports never starve CPU and cause false timeouts
    verdict = evaluate_solutions(run_id=run_id, split=split, solutions=solutions, test_specs=tests, max_workers=min(4, max(1, workers)))
    all_stats = [c.get_stats() for c in clients]
    tot_calls = sum(s["calls"] for s in all_stats)
    tot_ptok = sum(s["prompt_tokens"] for s in all_stats)
    tot_ctok = sum(s["completion_tokens"] for s in all_stats)
    tot_lat = sum(s["sum_latency_s"] for s in all_stats)
    stats = {
        "calls": tot_calls,
        "prompt_tokens": tot_ptok,
        "completion_tokens": tot_ctok,
        "total_tokens": tot_ptok + tot_ctok,
        "sum_latency_s": round(tot_lat, 3),
        "tok_per_s": round(tot_ctok / max(wall_s, 1e-6), 2),
        "endpoints": len(clients),
    }

    summary = {
        "run_id": run_id,
        "split": split,
        "mode": cfg.mode,
        "quant_profile": quant_profile,
        "model_id": model_id,
        "total_tasks": verdict.total_tasks,
        "passed_tasks": verdict.passed_tasks,
        "aggregate_score": verdict.aggregate_score,
        "suite_scores": verdict.suite_scores,
        "category_scores": verdict.category_scores,
        "error_breakdown": verdict.error_breakdown,
        "wall_s": wall_s,
        "llm_stats": stats,
        "active_skills": [s.skill_id for s in active_skills],
        "stale_skills": stale_skills,
        "sim_lessons_count": len(sim_lessons),
        "solve_config": asdict(cfg),
        "hmac_sha256": verdict.hmac_sha256,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # Save detailed diagnostics ONLY for dev (never write heldout test diagnostics!)
    (out_dir / "verdict.json").write_text(json.dumps(verdict.to_dict(), indent=2) + "\n", encoding="utf-8")

    # Log structured record to Qualia runtime table
    if qualia_table:
        row_record = {
            "run_id": run_id,
            "split": split,
            "mode": cfg.mode,
            "quant_profile": quant_profile,
            "total_tasks": int(verdict.total_tasks),
            "passed_tasks": int(verdict.passed_tasks),
            "aggregate_score": float(verdict.aggregate_score),
            "bcb_hard": float(verdict.suite_scores.get("bcb_hard", -1.0)),
            "lcb_v6": float(verdict.suite_scores.get("lcb_v6", -1.0)),
            "systems_sci": float(verdict.suite_scores.get("systems_sci", -1.0)),
            "starter_v1": float(verdict.suite_scores.get("starter_v1", -1.0)),
            "wall_s": float(wall_s),
            "llm_calls": int(stats["calls"]),
            "completion_tokens": int(stats["completion_tokens"]),
            "tok_per_s": float(stats["tok_per_s"]),
        }
        tbl_id = asyncio.run(_record_qualia_table(qualia_table, run_id, row_record))
        if tbl_id:
            summary["qualia_table_id"] = tbl_id
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated benchmark evaluation for funsy-rsi")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--mode", choices=["baseline_v0", "m1_hygiene", "m2_disc_debug", "m3_cosplay_mbr", "m4_full_rsi"], default="baseline_v0")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--base-urls", nargs="*", default=None, help="Multiple OpenAI-compatible endpoints (one per GPU)")
    parser.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--quant-profile", default="UD-Q8_K_XL")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--effort-init", default=None)
    parser.add_argument("--effort-repair", default="medium")
    parser.add_argument("--effort-ut", default="low")
    parser.add_argument("--repair-rounds", type=int, default=2)
    parser.add_argument("--cosplay-codes", type=int, default=3)
    parser.add_argument("--cosplay-tests", type=int, default=3)
    parser.add_argument("--cosplay-repair-rounds", type=int, default=1)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--system-prompt", type=Path, default=None)
    parser.add_argument("--sim-path", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-fast-path", action="store_true")
    parser.add_argument("--no-skill-routing", action="store_true")
    parser.add_argument("--api-probe", action="store_true")
    parser.add_argument("--qualia-table", default="inkling2-rsi-benchmark-results")
    args = parser.parse_args()

    default_temp = 0.2 if args.mode == "baseline_v0" else 0.7
    def _parse_eff(val: str | None) -> str | float | None:
        if val is None or val == "default":
            return None
        try:
            return float(val)
        except ValueError:
            return val

    cfg = SolveConfig(
        mode=args.mode,
        temperature=default_temp if args.temperature is None else args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort_init=_parse_eff(args.effort_init),
        reasoning_effort_repair=_parse_eff(args.effort_repair),
        reasoning_effort_ut=_parse_eff(args.effort_ut),
        max_repair_rounds=args.repair_rounds,
        cosplay_n_codes=args.cosplay_codes,
        cosplay_n_tests=args.cosplay_tests,
        cosplay_repair_rounds=args.cosplay_repair_rounds,
        use_skill_routing=not args.no_skill_routing,
        use_sim_memory=(args.mode == "m4_full_rsi") or (args.sim_path is not None),
        use_api_probe=args.api_probe or (args.mode == "m4_full_rsi"),
        adaptive_fast_path=not args.no_fast_path,
    )
    run_benchmark(
        repo_root=Path.cwd(),
        run_id=args.run_id,
        split=args.split,
        cfg=cfg,
        base_url=args.base_url,
        model_id=args.model_id,
        workers=args.workers,
        suites=args.suites,
        system_prompt_path=args.system_prompt,
        sim_path=args.sim_path,
        resume=not args.no_resume,
        qualia_table=args.qualia_table,
        quant_profile=args.quant_profile,
        base_urls=args.base_urls,
    )


if __name__ == "__main__":
    main()
