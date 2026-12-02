"""Compute complete publication-grade statistics across all Dev and k=3 Held-Out runs."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from scripts.analyze_results import paired_comparison


def main() -> None:
    root = Path("ledger/benchmarks")
    out: dict = {"dev_runs": {}, "heldout_runs": {}, "paired_tests": {}, "k3_summary": {}}

    for p in sorted(root.glob("*/summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        bucket = "dev_runs" if s["split"] == "dev" else "heldout_runs"
        out[bucket][s["run_id"]] = {
            "mode": s["mode"],
            "quant_profile": s["quant_profile"],
            "passed": s["passed_tasks"],
            "total": s["total_tasks"],
            "aggregate": s["aggregate_score"],
            "suite_scores": s["suite_scores"],
            "error_breakdown": s.get("error_breakdown", {}),
            "wall_s": s["wall_s"],
            "completion_tokens": s["llm_stats"]["completion_tokens"],
            "calls": s["llm_stats"]["calls"],
            "tok_per_s": s["llm_stats"]["tok_per_s"],
        }

    # Key paired statistical tests (exact McNemar + 5,000-resample paired bootstrap 95% CI)
    pairs = [
        ("dev_vllm_base_vs_m1", "vllm_baseline_v0_dev", "vllm_m1_hygiene_dev"),
        ("dev_vllm_base_vs_m2b", "vllm_baseline_v0_dev", "vllm_m2b_budget16k_disc_dev"),
        ("dev_vllm_base_vs_m3", "vllm_baseline_v0_dev", "vllm_m3_cosplay_mbr_dev"),
        ("dev_vllm_base_vs_m5", "vllm_baseline_v0_dev", "vllm_m5_gepa_cosplay_dev"),
        ("heldout_base_vs_m1", "vllm_baseline_v0_heldout", "vllm_m1_hygiene_heldout"),
        ("heldout_base_vs_winner_r1", "vllm_baseline_v0_heldout", "vllm_winner_heldout_r1"),
        ("heldout_base_vs_winner_r2", "vllm_baseline_v0_heldout", "vllm_winner_heldout_r2"),
        ("heldout_base_vs_winner_r3", "vllm_baseline_v0_heldout", "vllm_winner_heldout_r3"),
        ("heldout_m1_vs_winner_r3", "vllm_m1_hygiene_heldout", "vllm_winner_heldout_r3"),
    ]
    if (root / "colab_q4_gepa_m1_16k_dev/verdict.json").exists():
        pairs.append(("dev_q4_base_vs_colab_gepa_m1", "baseline_v0_dev", "colab_q4_gepa_m1_16k_dev"))

    for label, base_id, cand_id in pairs:
        bp = root / base_id / "verdict.json"
        cp = root / cand_id / "verdict.json"
        if bp.exists() and cp.exists():
            out["paired_tests"][label] = paired_comparison(bp, cp)

    # Multi-rollout k=3 held-out analysis (mean, sd, majority vote, pass@3)
    r_ids = ["vllm_winner_heldout_r1", "vllm_winner_heldout_r2", "vllm_winner_heldout_r3"]
    verdicts = [json.loads((root / rid / "verdict.json").read_text(encoding="utf-8")) for rid in r_ids]
    aggs = [v["aggregate_score"] for v in verdicts]
    suites = sorted(verdicts[0]["suite_scores"].keys())
    suite_mean_sd = {}
    for su in suites:
        vals = [v["suite_scores"][su] for v in verdicts]
        suite_mean_sd[su] = {
            "mean": round(statistics.mean(vals), 4),
            "sd": round(statistics.stdev(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    # Per-task pass counts across the 3 rollouts
    per_task: dict[str, list[bool]] = {}
    per_task_suite: dict[str, str] = {}
    for v in verdicts:
        for d in v["details"]:
            per_task.setdefault(d["task_id"], []).append(bool(d["passed"]))
            per_task_suite[d["task_id"]] = d["suite"]

    n_tot = len(per_task)
    maj_pass = sum(1 for flags in per_task.values() if sum(flags) >= 2)
    any_pass = sum(1 for flags in per_task.values() if any(flags))
    all_pass = sum(1 for flags in per_task.values() if all(flags))

    out["k3_summary"] = {
        "n_tasks": n_tot,
        "rollout_scores": [round(a, 4) for a in aggs],
        "mean": round(statistics.mean(aggs), 4),
        "sd": round(statistics.stdev(aggs), 4),
        "majority_2of3_count": maj_pass,
        "majority_2of3_rate": round(maj_pass / n_tot, 4),
        "pass_at_3_count": any_pass,
        "pass_at_3_rate": round(any_pass / n_tot, 4),
        "pass_all_3_count": all_pass,
        "pass_all_3_rate": round(all_pass / n_tot, 4),
        "suite_mean_sd": suite_mean_sd,
    }

    out_path = Path("ledger/paper_stats.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["k3_summary"], indent=2))
    print("\n=== PAIRED TESTS SUMMARY ===")
    for k, v in out["paired_tests"].items():
        print(
            f"{k:30s}: {v['base_score']*100:5.1f}% -> {v['cand_score']*100:5.1f}% "
            f"(delta={v['delta']*100:+5.1f}pp, 95% CI [{v['ci95_low']*100:+.1f}, {v['ci95_high']*100:+.1f}], "
            f"McNemar p={v['mcnemar_p']:.5f})"
        )


if __name__ == "__main__":
    main()
