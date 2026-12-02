"""Layer 5: GEPA / optimize_anything reflective Pareto prompt evolution (arXiv:2507.19457, 2605.19633)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from core.llm_client import LLMClient
from core.schemas import ParetoCandidate


def is_dominated(a: ParetoCandidate, b: ParetoCandidate) -> bool:
    """Return True if candidate `b` strictly dominates candidate `a` across category scores."""
    cats = set(a.category_scores) | set(b.category_scores)
    if not cats:
        return b.aggregate_score > a.aggregate_score
    no_worse = all(b.category_scores.get(c, 0.0) >= a.category_scores.get(c, 0.0) for c in cats)
    strictly_better = any(b.category_scores.get(c, 0.0) > a.category_scores.get(c, 0.0) for c in cats)
    return no_worse and strictly_better


def non_dominated_frontier(candidates: list[ParetoCandidate]) -> list[ParetoCandidate]:
    """Return the Pareto-non-dominated subset of candidates."""
    frontier: list[ParetoCandidate] = []
    for cand in candidates:
        if not any(is_dominated(cand, other) for other in candidates if other.candidate_id != cand.candidate_id):
            frontier.append(cand)
    return frontier


def pareto_select(candidates: list[ParetoCandidate], rng: random.Random | None = None) -> ParetoCandidate:
    """Sample a frontier candidate weighted by how many categories it leads/ties on."""
    if not candidates:
        raise ValueError("Cannot select from an empty Pareto candidate list")
    frontier = non_dominated_frontier(candidates)
    if len(frontier) == 1:
        return frontier[0]

    cats = sorted({c for cand in frontier for c in cand.category_scores})
    weights: list[float] = []
    for cand in frontier:
        wins = 1.0
        for cat in cats:
            best_cat = max(x.category_scores.get(cat, 0.0) for x in frontier)
            if cand.category_scores.get(cat, 0.0) >= best_cat - 1e-9:
                wins += 1.0
        weights.append(wins)

    chooser = rng or random.Random()
    return chooser.choices(frontier, weights=weights, k=1)[0]


def load_pareto_pool(pool_path: Path) -> list[ParetoCandidate]:
    if not pool_path.exists():
        return []
    raw = json.loads(pool_path.read_text(encoding="utf-8"))
    return [ParetoCandidate.model_validate(item) for item in raw]


def update_frontier(
    pool_path: Path,
    candidate: ParetoCandidate,
    max_size: int = 12,
) -> list[ParetoCandidate]:
    """Add `candidate`, prune dominated entries (keeping top aggregate up to max_size), and persist."""
    existing = [c for c in load_pareto_pool(pool_path) if c.candidate_id != candidate.candidate_id]
    existing.append(candidate)
    frontier = non_dominated_frontier(existing)
    frontier.sort(key=lambda c: c.aggregate_score, reverse=True)
    frontier = frontier[:max_size]
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    pool_path.write_text(
        json.dumps([c.model_dump() for c in frontier], indent=2) + "\n",
        encoding="utf-8",
    )
    return frontier


def propose_gepa_mutation(
    parent_candidate: ParetoCandidate,
    side_info_md: str,
    llm_client: LLMClient,
) -> str:
    """Reflect on execution Side Information to mutate a prompt/text artifact."""
    sys_prompt = (
        "You are a GEPA reflective prompt optimizer. Read the current prompt artifact and execution "
        "side information (failing task diagnostics), diagnose what instruction is missing or misleading, "
        "and return ONLY the improved full text of the artifact with no markdown fence wrappers."
    )
    user_prompt = (
        f"## Artifact Path: {parent_candidate.artifact_path}\n"
        f"## Parent Score: {parent_candidate.aggregate_score:.4f} ({parent_candidate.category_scores})\n\n"
        f"## Current Artifact Text\n{parent_candidate.artifact_text.strip()}\n\n"
        f"## Execution Side Information\n{side_info_md.strip()}\n"
    )
    if hasattr(llm_client, "complete_with_meta"):
        res = llm_client.complete_with_meta(
            sys_prompt, user_prompt, temperature=0.4, max_tokens=4096, reasoning_effort=0.35, auto_recover_truncation=False
        )
        mutated = res.content.strip()
    else:
        mutated = llm_client.complete(sys_prompt, user_prompt).strip()
    if mutated.startswith("```") and mutated.endswith("```"):
        lines = mutated.splitlines()
        if len(lines) >= 2:
            mutated = "\n".join(lines[1:-1]).strip()
    return (mutated + "\n") if mutated else parent_candidate.artifact_text
