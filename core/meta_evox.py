"""Layer 8: EvoX meta-strategy stagnation detection and hot-swapping (arXiv:2602.23413)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from core.policy import audit_python_source
from core.schemas import HarnessNode, StrategyMetrics

STRATEGY_POOL = ["ucb_ahe", "gepa_pareto", "exploit_best", "explore_diverse"]


def compute_window_gain(nodes: list[HarnessNode], window_size: int = 3) -> tuple[float, float, int]:
    """Compute (delta_heldout, promotion_rate, consecutive_rejections) over the trailing window."""
    if not nodes:
        return 0.0, 0.0, 0
    recent = nodes[-window_size:]
    promoted_recent = [n for n in recent if n.status == "promoted"]
    promotion_rate = len(promoted_recent) / len(recent)

    prior_nodes = nodes[:-window_size]
    prior_best = max((n.heldout_score for n in prior_nodes if n.status == "promoted"), default=nodes[0].heldout_score)
    recent_best = max((n.heldout_score for n in nodes if n.status == "promoted"), default=prior_best)
    delta_heldout = recent_best - prior_best

    consecutive_rejections = 0
    for n in reversed(nodes):
        if n.status == "rejected":
            consecutive_rejections += 1
        else:
            break

    return round(delta_heldout, 6), round(promotion_rate, 4), consecutive_rejections


def detect_stagnation(
    nodes: list[HarnessNode],
    window_size: int = 3,
    threshold: float = 0.01,
    max_consecutive_rejections: int = 2,
) -> bool:
    """Return True if search progress has stalled over the trailing window."""
    if len(nodes) <= 1:
        return False
    delta, _promo_rate, consec_rej = compute_window_gain(nodes, window_size=window_size)
    if consec_rej >= max_consecutive_rejections:
        return True
    if len(nodes) > window_size and delta < threshold:
        return True
    return False


def load_strategy_history(history_path: Path) -> list[StrategyMetrics]:
    if not history_path.exists():
        return []
    entries: list[StrategyMetrics] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(StrategyMetrics.model_validate_json(line))
    return entries


def append_strategy_metric(history_path: Path, metric: StrategyMetrics) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(metric.model_dump_json() + "\n")


def select_next_strategy(
    current_strategy: str,
    history_path: Path,
) -> str:
    """Pick an untried strategy first, otherwise highest-scoring non-current strategy."""
    history = load_strategy_history(history_path)
    tried = {m.strategy_name for m in history} | {current_strategy}
    for cand in STRATEGY_POOL:
        if cand not in tried:
            return cand

    best_by_name: dict[str, float] = {}
    for m in history:
        if m.strategy_name != current_strategy:
            prev = best_by_name.get(m.strategy_name, -1.0)
            best_by_name[m.strategy_name] = max(prev, m.score_j)

    if best_by_name:
        return max(best_by_name, key=lambda k: best_by_name[k])

    idx = STRATEGY_POOL.index(current_strategy) if current_strategy in STRATEGY_POOL else 0
    return STRATEGY_POOL[(idx + 1) % len(STRATEGY_POOL)]


def load_active_strategy_name(state_path: Path, default: str = "ucb_ahe") -> str:
    if not state_path.exists():
        return default
    data = json.loads(state_path.read_text(encoding="utf-8"))
    return str(data.get("active_strategy", default))


def save_active_strategy_name(state_path: Path, strategy_name: str) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"active_strategy": strategy_name}, indent=2) + "\n", encoding="utf-8")


def validate_custom_strategy(strategy_path: Path, sample_nodes: list[HarnessNode]) -> tuple[bool, str]:
    """Deterministic smoke gate for any agent-edited harness/search_strategy.py."""
    if not strategy_path.exists():
        return False, "Missing search_strategy.py"
    source = strategy_path.read_text(encoding="utf-8")
    audit = audit_python_source(source, filename=str(strategy_path))
    if not audit.passed:
        return False, "; ".join(audit.violations)

    try:
        spec = importlib.util.spec_from_file_location("harness.search_strategy_check", strategy_path)
        if spec is None or spec.loader is None:
            return False, "Could not load module spec"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "select_parent_and_mode", None)
        if fn is None:
            return False, "Missing select_parent_and_mode()"
        parent, mode = fn(sample_nodes, "ucb_ahe", 0.15)
        if not isinstance(parent, HarnessNode) or mode not in ("ahe_code", "gepa_prompt"):
            return False, f"Invalid return value: {(parent, mode)}"
        return True, "ok"
    except Exception as exc:
        return False, f"Strategy validation error: {exc}"
