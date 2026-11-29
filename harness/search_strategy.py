"""Mutable Layer-8 parent/mutation search strategy (evolvable under EvoX)."""

from __future__ import annotations

import math

from core.schemas import HarnessNode


def select_parent_and_mode(
    nodes: list[HarnessNode],
    strategy_name: str = "ucb_ahe",
    exploration_c: float = 0.15,
) -> tuple[HarnessNode, str]:
    """Select parent node and mutation mode ('ahe_code' or 'gepa_prompt')."""
    promoted = [n for n in nodes if n.status == "promoted"]
    if not promoted:
        raise ValueError("No promoted HarnessNode available to select as parent")

    if strategy_name == "gepa_pareto":
        best = max(promoted, key=lambda n: (n.heldout_score, n.dev_score))
        return best, "gepa_prompt"

    if strategy_name == "exploit_best":
        best = max(promoted, key=lambda n: (n.heldout_score, n.dev_score))
        return best, "ahe_code"

    if strategy_name == "explore_diverse":
        least_visited = min(promoted, key=lambda n: (n.visits, -n.heldout_score))
        return least_visited, "ahe_code"

    # Default: "ucb_ahe"
    total_visits = sum(max(1, n.visits) for n in promoted)

    def ucb(node: HarnessNode) -> float:
        return node.heldout_score + exploration_c * math.sqrt(math.log(total_visits + 1) / max(1, node.visits))

    return max(promoted, key=ucb), "ahe_code"
