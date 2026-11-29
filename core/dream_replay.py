"""Layer 8: Dream-RSI offline replay simulator over recorded experiment trees (arXiv:2609.14858)."""

from __future__ import annotations

import math
from pathlib import Path

from core.schemas import DreamPolicyResult, HarnessNode


def _load_nodes(tree_path: Path) -> list[HarnessNode]:
    if not tree_path.exists():
        return []
    nodes: list[HarnessNode] = []
    for line in tree_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            nodes.append(HarnessNode.model_validate_json(line))
    return nodes


def _simulate_policy_auc(
    nodes: list[HarnessNode],
    exploration_c: float,
    min_dev_gain: float,
) -> float:
    """Replay recorded tree nodes offline to estimate normalized Pareto/progress AUC."""
    promoted = [n for n in nodes if n.status == "promoted"]
    if not promoted:
        return 0.0

    by_parent: dict[str | None, list[HarnessNode]] = {}
    for n in nodes:
        by_parent.setdefault(n.parent_id, []).append(n)

    total_visits = sum(max(1, n.visits) for n in promoted)
    best_so_far = promoted[0].heldout_score
    auc_sum = 0.0

    for step_idx, node in enumerate(nodes[1:], start=1):
        # Score how well this policy's UCB + min_dev_gain threshold captures true heldout gains
        # while avoiding rejected/low-gain rollouts
        ucb_scores = {
            p.node_id: p.heldout_score + exploration_c * math.sqrt(math.log(total_visits + 1) / max(1, p.visits))
            for p in promoted
        }
        chosen_parent = max(ucb_scores, key=lambda k: ucb_scores[k])
        parent_node = next((n for n in promoted if n.node_id == node.parent_id), promoted[0])
        dev_gain = node.dev_score - parent_node.dev_score

        accepted_by_policy = (node.parent_id == chosen_parent or dev_gain >= min_dev_gain) and (dev_gain >= min_dev_gain)
        if accepted_by_policy and node.status == "promoted":
            best_so_far = max(best_so_far, node.heldout_score)
        elif accepted_by_policy and node.status == "rejected":
            best_so_far = max(0.0, best_so_far - 0.02)

        auc_sum += best_so_far

    steps = max(1, len(nodes) - 1)
    return round(auc_sum / steps, 6)


def replay_tree_offline(
    tree_path: Path,
    candidate_cs: list[float] | None = None,
    candidate_min_gains: list[float] | None = None,
    output_path: Path | None = None,
) -> DreamPolicyResult:
    """Evaluate candidate search policies offline on recorded tree.jsonl without LLM/Modal calls."""
    nodes = _load_nodes(tree_path)
    cs = candidate_cs or [0.05, 0.15, 0.30, 0.50]
    gains = candidate_min_gains or [0.005, 0.01, 0.05]

    best_auc = -1.0
    best_c = cs[0]
    best_g = gains[0]

    for c in cs:
        for g in gains:
            auc = _simulate_policy_auc(nodes, exploration_c=c, min_dev_gain=g)
            if auc > best_auc:
                best_auc = auc
                best_c = c
                best_g = g

    result = DreamPolicyResult(
        best_policy=f"ucb_c={best_c}_min_dev_gain={best_g}",
        best_exploration_c=best_c,
        best_min_dev_gain=best_g,
        pareto_auc=max(0.0, best_auc),
        episodes_replayed=len(nodes),
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result
