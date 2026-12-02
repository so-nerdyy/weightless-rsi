"""Layer 4 & Layer 2: GUARD Soft-HURT non-regression gate + SIM Self-Improvement Memory (arXiv:2611.x)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")


@dataclass
class GuardDecision:
    accepted: bool
    aggregate_delta: float
    max_category_regret: float
    regressed_categories: list[str] = field(default_factory=list)
    reason: str = ""


def guard_soft_hurt_gate(
    parent_agg: float,
    cand_agg: float,
    parent_cats: dict[str, float],
    cand_cats: dict[str, float],
    min_gain: float = 0.005,
    max_cat_regret: float = 0.05,
    regret_penalty: float = 0.5,
) -> GuardDecision:
    """GUARD regret-guided non-regression gate preventing catastrophic forgetting across domains.

    Computes per-category regret `max(0, parent_c - cand_c)` and penalizes aggregate delta.
    Rejects if any category regresses beyond `max_cat_regret` or if regret-adjusted gain < `min_gain`.
    """
    agg_delta = cand_agg - parent_agg
    regressed: list[str] = []
    max_regret = 0.0
    total_regret = 0.0
    for cat, p_val in parent_cats.items():
        c_val = cand_cats.get(cat, 0.0)
        reg = max(0.0, p_val - c_val)
        if reg > max_regret:
            max_regret = reg
        total_regret += reg
        if reg > max_cat_regret + 1e-9:
            regressed.append(f"{cat}: {p_val:.3f}->{c_val:.3f}")

    mean_regret = total_regret / max(1, len(parent_cats))
    adjusted_gain = agg_delta - regret_penalty * mean_regret

    if regressed:
        return GuardDecision(
            accepted=False,
            aggregate_delta=round(agg_delta, 6),
            max_category_regret=round(max_regret, 6),
            regressed_categories=regressed,
            reason=f"Category regret exceeded {max_cat_regret}: {', '.join(regressed)}",
        )
    if adjusted_gain < min_gain:
        return GuardDecision(
            accepted=False,
            aggregate_delta=round(agg_delta, 6),
            max_category_regret=round(max_regret, 6),
            reason=f"Regret-adjusted gain {adjusted_gain:.4f} < min_gain {min_gain:.4f}",
        )
    return GuardDecision(
        accepted=True,
        aggregate_delta=round(agg_delta, 6),
        max_category_regret=round(max_regret, 6),
        reason=f"Accepted (delta={agg_delta:+.4f}, adjusted={adjusted_gain:+.4f}, max_cat_regret={max_regret:.4f})",
    )


@dataclass
class SIMLesson:
    lesson_id: str
    suite: str
    category: str
    root_cause: str
    rule: str
    keywords: list[str] = field(default_factory=list)
    verified_gain: float = 0.0


def load_sim_lessons(path: Path) -> list[SIMLesson]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [SIMLesson(**item) for item in raw]


def save_sim_lessons(path: Path, lessons: list[SIMLesson]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(l) for l in lessons], indent=2) + "\n", encoding="utf-8")


def retrieve_sim_lessons(
    task_prompt: str,
    suite: str,
    category: str,
    lessons: list[SIMLesson],
    top_k: int = 3,
) -> list[SIMLesson]:
    """Retrieve the most relevant SIM root-cause lessons for a task (suite + keyword match)."""
    if not lessons or top_k <= 0:
        return []
    q_tokens = {t.lower() for t in _WORD_RE.findall(f"{suite} {category} {task_prompt}")}
    scored: list[tuple[float, SIMLesson]] = []
    for lesson in lessons:
        score = 0.0
        if lesson.suite == suite or lesson.suite == "all":
            score += 0.5
        if lesson.category == category or lesson.category == "all":
            score += 0.4
        kw_tokens = {k.lower() for k in lesson.keywords} | {t.lower() for t in _WORD_RE.findall(lesson.rule)}
        overlap = len(q_tokens & kw_tokens)
        score += min(1.0, overlap / 6.0)
        if score >= 0.55:
            scored.append((score, lesson))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [l for _, l in scored[:top_k]]


def format_sim_context(lessons: list[SIMLesson]) -> str:
    if not lessons:
        return ""
    lines = ["## Verified Failure-Avoidance Memory (SIM)"]
    for l in lessons:
        lines.append(f"- [{l.root_cause}] {l.rule}")
    return "\n".join(lines)
