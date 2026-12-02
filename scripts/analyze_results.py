"""Statistical comparison (paired McNemar exact test + bootstrap 95% CI) and summary reporting for funsy-rsi."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts (b=base_only, c=cand_only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Binomial tail P(X <= k) for X ~ Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_comparison(base_verdict_path: Path, cand_verdict_path: Path, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]:
    base = json.loads(base_verdict_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_verdict_path.read_text(encoding="utf-8"))
    b_map = {d["task_id"]: bool(d["passed"]) for d in base["details"]}
    c_map = {d["task_id"]: bool(d["passed"]) for d in cand["details"]}
    common = sorted(set(b_map) & set(c_map))
    if not common:
        raise ValueError("No common tasks between verdicts")

    both_pass = sum(1 for t in common if b_map[t] and c_map[t])
    both_fail = sum(1 for t in common if not b_map[t] and not c_map[t])
    base_only = sum(1 for t in common if b_map[t] and not c_map[t])
    cand_only = sum(1 for t in common if not b_map[t] and c_map[t])

    b_rate = sum(1 for t in common if b_map[t]) / len(common)
    c_rate = sum(1 for t in common if c_map[t]) / len(common)
    delta = c_rate - b_rate

    rng = random.Random(seed)
    diffs = [(1.0 if c_map[t] else 0.0) - (1.0 if b_map[t] else 0.0) for t in common]
    boots = []
    n = len(diffs)
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]

    # Per-suite deltas
    suite_of = {d["task_id"]: d["suite"] for d in cand["details"]}
    suite_deltas = {}
    for s in sorted(set(suite_of.values())):
        tids = [t for t in common if suite_of[t] == s]
        sb = sum(1 for t in tids if b_map[t]) / len(tids)
        sc = sum(1 for t in tids if c_map[t]) / len(tids)
        suite_deltas[s] = {
            "n": len(tids),
            "base": round(sb, 4),
            "cand": round(sc, 4),
            "delta": round(sc - sb, 4),
        }

    return {
        "base_run": base["run_id"],
        "cand_run": cand["run_id"],
        "split": cand["split"],
        "n_tasks": len(common),
        "base_score": round(b_rate, 6),
        "cand_score": round(c_rate, 6),
        "delta": round(delta, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
        "mcnemar_p": round(_mcnemar_exact_p(base_only, cand_only), 6),
        "contingency": {
            "both_pass": both_pass,
            "cand_only_gained": cand_only,
            "base_only_regressed": base_only,
            "both_fail": both_fail,
        },
        "suite_deltas": suite_deltas,
    }


if __name__ == "__main__":
    res = paired_comparison(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(res, indent=2))
