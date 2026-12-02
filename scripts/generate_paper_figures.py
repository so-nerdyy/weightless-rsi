"""Generate 3 publication-quality Matplotlib SVG figures for RESULTS.md and Qualia Knowledge."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qualia


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def main() -> None:
    set_pub_style()
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)

    stats = json.loads(Path("ledger/paper_stats.json").read_text(encoding="utf-8"))
    evo = json.loads(Path("ledger/rsi_v2/evolution_summary.json").read_text(encoding="utf-8"))
    dev = stats["dev_runs"]
    ho = stats["heldout_runs"]
    k3 = stats["k3_summary"]

    # ------------------------------------------------------------------
    # Figure 1: Layer-by-Layer Dev Ablations & Isolated 80-Task Held-Out Confirmation
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    dev_items = [
        ("Baseline v0\n(raw)", dev["vllm_baseline_v0_dev"]["aggregate"] * 100, "#7f8c8d"),
        ("M1: Serving &\nEffort Hygiene", dev["vllm_m1_hygiene_dev"]["aggregate"] * 100, "#3498db"),
        ("M2b: 16k Budget\n+ DISC Debug", dev["vllm_m2b_budget16k_disc_dev"]["aggregate"] * 100, "#2980b9"),
        ("M3: CoSPlay\n+ MBR + JD", dev["vllm_m3_cosplay_mbr_dev"]["aggregate"] * 100, "#1abc9c"),
        ("M5: GEPA +\nCoSPlay + API", dev["vllm_m5_gepa_cosplay_dev"]["aggregate"] * 100, "#16a085"),
    ]
    if "colab_q4_gepa_m1_16k_dev" in dev:
        dev_items.append(("Colab-L4 Q4\n(GEPA + M1)", dev["colab_q4_gepa_m1_16k_dev"]["aggregate"] * 100, "#9b59b6"))

    x1 = np.arange(len(dev_items))
    bars1 = ax1.bar(x1, [d[1] for d in dev_items], color=[d[2] for d in dev_items], width=0.62, edgecolor="#2c3e50", linewidth=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([d[0] for d in dev_items], fontsize=9.2)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_ylim(0, 72)
    ax1.set_title("A. Dev Split Ablation Ladder (n = 44 tasks)")
    for b, (_, val, _) in zip(bars1, dev_items):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Right panel: 80-Task Isolated Held-Out Breakdown by Suite
    suites = ["aggregate", "lcb_v6", "bcb_hard", "systems_sci", "starter_v1"]
    suite_labels = ["Aggregate\n(n=80)", "LiveCodeBench\nv6 (n=32)", "BigCodeBench\nHard (n=40)", "Systems/Sci\n(n=4)", "Starter v1\n(n=4)"]

    def _sval(run_dict: dict, su: str) -> float:
        return (run_dict["aggregate"] if su == "aggregate" else run_dict["suite_scores"][su]) * 100

    base_ho = [_sval(ho["vllm_baseline_v0_heldout"], s) for s in suites]
    m1_ho = [_sval(ho["vllm_m1_hygiene_heldout"], s) for s in suites]
    win_mean = [
        (k3["mean"] if s == "aggregate" else k3["suite_mean_sd"][s]["mean"]) * 100
        for s in suites
    ]
    win_sd = [
        (k3["sd"] if s == "aggregate" else k3["suite_mean_sd"][s]["sd"]) * 100
        for s in suites
    ]

    x2 = np.arange(len(suites))
    w = 0.26
    ax2.bar(x2 - w, base_ho, width=w, label="Baseline v0", color="#95a5a6", edgecolor="#2c3e50", linewidth=0.7)
    ax2.bar(x2, m1_ho, width=w, label="M1 Hygiene + GEPA (1-shot)", color="#3498db", edgecolor="#2c3e50", linewidth=0.7)
    ax2.bar(
        x2 + w, win_mean, yerr=win_sd, capsize=3.5, width=w,
        label="Winning RSI Stack (k=3 mean ± SD)", color="#16a085", edgecolor="#2c3e50", linewidth=0.7,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(suite_labels, fontsize=9.0)
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("B. Isolated Held-Out Confirmation (n = 80 tasks)")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    for i in range(len(suites)):
        ax2.text(x2[i] - w, base_ho[i] + 1.8, f"{base_ho[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#555")
        ax2.text(x2[i] + w, win_mean[i] + win_sd[i] + 1.8, f"{win_mean[i]:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0e6251")

    fig.suptitle("Frozen Inkling-2-Mini Non-Backprop RSI: Dev Ablations & Isolated Held-Out Transfer", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    qualia.save_figure(fig, str(fig_dir / "ablation_and_heldout.svg"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Compute-Accuracy Pareto Frontier (Tokens/Task vs. Held-Out & Dev Accuracy)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    points = [
        ("Baseline v0 (Held-Out)", ho["vllm_baseline_v0_heldout"]["completion_tokens"] / 80 / 1000, ho["vllm_baseline_v0_heldout"]["aggregate"] * 100, "#7f8c8d", "o", (12, 8)),
        ("M1 + GEPA 1-shot (Held-Out)", ho["vllm_m1_hygiene_heldout"]["completion_tokens"] / 80 / 1000, ho["vllm_m1_hygiene_heldout"]["aggregate"] * 100, "#2980b9", "s", (12, 8)),
        ("Winner CoSPlay-MBR k=3 (Held-Out)", np.mean([ho[f"vllm_winner_heldout_r{i}"]["completion_tokens"] for i in (1, 2, 3)]) / 80 / 1000, k3["mean"] * 100, "#16a085", "D", (-125, -42)),
        ("Baseline v0 (Dev)", dev["vllm_baseline_v0_dev"]["completion_tokens"] / 44 / 1000, dev["vllm_baseline_v0_dev"]["aggregate"] * 100, "#bdc3c7", "^", (12, -16)),
        ("M1 Hygiene (Dev)", dev["vllm_m1_hygiene_dev"]["completion_tokens"] / 44 / 1000, dev["vllm_m1_hygiene_dev"]["aggregate"] * 100, "#5dade2", "^", (12, -12)),
        ("M3 CoSPlay-MBR (Dev)", dev["vllm_m3_cosplay_mbr_dev"]["completion_tokens"] / 44 / 1000, dev["vllm_m3_cosplay_mbr_dev"]["aggregate"] * 100, "#1abc9c", "^", (-140, 12)),
    ]
    for label, x_k, y_pct, color, marker, offset in points:
        ax.scatter(x_k, y_pct, s=115, color=color, marker=marker, edgecolor="#1c2833", linewidth=1.0, zorder=5)
        ax.annotate(
            f"{label}\n({x_k:.1f}k tok/task, {y_pct:.1f}%)",
            (x_k, y_pct), xytext=offset, textcoords="offset points",
            fontsize=8.5, fontweight="bold" if "Held-Out" in label else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=color, alpha=0.6, lw=0.9),
        )

    # Connect Held-Out Pareto line
    ho_xs = [points[1][1], points[2][1]]
    ho_ys = [points[1][2], points[2][2]]
    ax.plot(ho_xs, ho_ys, linestyle="--", color="#16a085", alpha=0.7, linewidth=1.6, label="Held-Out Pareto Frontier")
    ax.set_xlabel("Mean Completion Tokens per Task (thousands)")
    ax.set_ylabel("Pass Rate (%)")
    ax.set_xlim(2, 39)
    ax.set_ylim(18, 66)
    ax.set_title("Test-Time Compute vs. Accuracy Pareto Frontier (Frozen Inkling-2-Mini)")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    qualia.save_figure(fig, str(fig_dir / "pareto_compute_efficiency.svg"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Autonomous Closed-Loop RSI Trajectory (GUARD Soft-HURT + EvoX)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    iters = [0] + [it["iter"] for it in evo["iterations"]]
    agg_vals = [dev["vllm_m4_skills_api_dev"]["aggregate"] * 100] + [it["dev_score"] * 100 for it in evo["iterations"]]
    lcb_vals = [dev["vllm_m4_skills_api_dev"]["suite_scores"]["lcb_v6"] * 100] + [it["suite_scores"]["lcb_v6"] * 100 for it in evo["iterations"]]
    bcb_vals = [dev["vllm_m4_skills_api_dev"]["suite_scores"]["bcb_hard"] * 100] + [it["suite_scores"]["bcb_hard"] * 100 for it in evo["iterations"]]
    accepted = [True] + [bool(it["accepted"]) for it in evo["iterations"]]

    # Monotonic active incumbent curve
    incumbent = [agg_vals[0]]
    for idx in range(1, len(agg_vals)):
        incumbent.append(agg_vals[idx] if accepted[idx] else incumbent[-1])

    ax.plot(iters, incumbent, color="#16a085", linewidth=2.6, label="GUARD-Protected Incumbent (Dev Aggregate)")
    ax.plot(iters, lcb_vals, color="#2980b9", linestyle="--", marker="o", markersize=6.5, alpha=0.85, label="Candidate lcb_v6")
    ax.plot(iters, bcb_vals, color="#e67e22", linestyle=":", marker="s", markersize=6.5, alpha=0.85, label="Candidate bcb_hard")

    for i, (x, y, acc) in enumerate(zip(iters, agg_vals, accepted)):
        if i == 0:
            ax.scatter(x, y, s=90, color="#16a085", edgecolor="#1c2833", zorder=6)
            continue
        it_info = evo["iterations"][i - 1]
        if acc:
            ax.scatter(x, y, s=130, color="#27ae60", marker="*", edgecolor="#1c2833", zorder=7)
            ax.annotate(
                f"ACCEPTED (GEPA)\n{y:.1f}% (0% regret)",
                (x, y), xytext=(8, 12), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color="#1e8449",
                bbox=dict(boxstyle="round,pad=0.2", fc="#eafaf1", ec="#27ae60"),
            )
        else:
            ax.scatter(x, y, s=95, color="#c0392b", marker="X", edgecolor="#1c2833", zorder=7)
            short_why = "GUARD rejected:\nbcb -10pp" if i == 1 else ("GUARD rejected:\nno gain" if i == 3 else "GUARD rejected:\nlcb -6.2pp")
            dy = 14 if i == 1 else (-38 if i == 3 else -38)
            dx = -34 if i == 4 else -24
            ax.annotate(
                short_why, (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.2, color="#922b21",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fdedec", ec="#c0392b"),
                arrowprops=dict(arrowstyle="-", color="#c0392b", alpha=0.6, lw=0.8),
            )

    ax.set_xticks(iters)
    ax.set_xticklabels(["Parent\n(M4)", "Iter 1\nSIM+Skills\n(ucb_ahe)", "Iter 2\nGEPA Prompt\n(gepa_pareto)", "Iter 3\nGEPA Prompt\n(gepa_pareto)", "Iter 4\nGEPA Prompt\n(exploit_best)"], fontsize=9.0)
    ax.set_ylabel("Dev Pass Rate (%)")
    ax.set_ylim(18, 86)
    ax.set_title("Autonomous RSI Trajectory: GUARD Soft-HURT & EvoX Hot-Swapping", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    plt.tight_layout()
    qualia.save_figure(fig, str(fig_dir / "rsi_evolution_trajectory.svg"))
    plt.close(fig)
    print("[ok] Saved 3 SVG figures in figures/")


if __name__ == "__main__":
    main()
