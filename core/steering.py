"""Layer 7: ASA representation engineering, GCAD attention steering, and serving controls (arXiv:2602.04935, 2605.10664)."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

from core.schemas import SteeringConfig


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(_dot(v, v))


def compute_dim_vector(
    pos_activations: Sequence[Sequence[float]],
    neg_activations: Sequence[Sequence[float]],
) -> list[float]:
    """ASA Difference-in-Means shared tool-boundary vector v_b."""
    if not pos_activations or not neg_activations:
        raise ValueError("Both positive and negative activation sets must be non-empty")
    dim = len(pos_activations[0])
    pos_mean = [sum(row[i] for row in pos_activations) / len(pos_activations) for i in range(dim)]
    neg_mean = [sum(row[i] for row in neg_activations) / len(neg_activations) for i in range(dim)]
    return [p - n for p, n in zip(pos_mean, neg_mean)]


def orthogonalize_schema_vector(
    v_schema: Sequence[float],
    v_boundary: Sequence[float],
) -> list[float]:
    """Gram-Schmidt projection removing shared boundary component v_b from domain schema vector v_s."""
    denom = _dot(v_boundary, v_boundary)
    if denom <= 1e-12:
        return list(v_schema)
    coeff = _dot(v_schema, v_boundary) / denom
    return [s - coeff * b for s, b in zip(v_schema, v_boundary)]


def asa_abstention_gate(
    readiness_prob: float,
    rescue_threshold: float = 0.65,
    suppress_threshold: float = 0.35,
) -> Literal["rescue", "suppress", "abstain"]:
    """ASA signed abstention gate: rescue missed calls, suppress spurious ones, or abstain."""
    if readiness_prob >= rescue_threshold:
        return "rescue"
    if readiness_prob <= suppress_threshold:
        return "suppress"
    return "abstain"


def gcad_attention_delta(
    query_vec: Sequence[float],
    mean_sys_key: Sequence[float],
    cropped_attn_delta: Sequence[float],
    alpha: float = 0.5,
) -> list[float]:
    """GCAD query-key compatibility gated attention delta (prevents multi-turn KV drift)."""
    q_norm = _norm(query_vec)
    k_norm = _norm(mean_sys_key)
    if q_norm <= 1e-12 or k_norm <= 1e-12:
        return [0.0 for _ in cropped_attn_delta]
    cos_sim = max(0.0, _dot(query_vec, mean_sys_key) / (q_norm * k_norm))
    scale = alpha * cos_sim
    return [scale * d for d in cropped_attn_delta]


def build_serving_extras(
    config: SteeringConfig,
    json_mode: bool = False,
    slot_id: int | None = None,
) -> dict[str, Any]:
    """Build llama-server / OpenAI-compatible serving control extensions."""
    if not config.enabled:
        return {}
    extras: dict[str, Any] = {}
    if json_mode and config.json_grammar_for_evolver:
        extras["response_format"] = {"type": "json_object"}
    if config.cache_prompt_slots:
        extras["cache_prompt"] = True
        if slot_id is not None:
            extras["id_slot"] = slot_id
    return extras


def judgment_distribution_score(
    logprobs_content: Sequence[dict[str, Any]],
    valid_scores: Sequence[int] = (1, 2, 3, 4, 5),
) -> tuple[float, float] | None:
    """Judgment Distribution (arXiv:2503.03064): extract (mean, risk_averse_mean) from judge token logprobs.

    Computes softmax over valid discrete rating tokens at the first rating-token decision position,
    avoiding tie-heavy greedy quantization. Risk-averse mean: RAM = E[X] - sigma_-(X).
    """
    valid_map = {str(s): float(s) for s in valid_scores}
    # Scan from the end so reasoning tokens containing digits do not shadow the final rating token
    for tok_info in reversed(logprobs_content):
        top_lps = tok_info.get("top_logprobs") or []
        scores_lp: dict[float, float] = {}
        for entry in top_lps:
            tok = str(entry.get("token", "")).strip()
            lp = entry.get("logprob")
            if tok in valid_map and isinstance(lp, (int, float)):
                val = valid_map[tok]
                if val not in scores_lp or lp > scores_lp[val]:
                    scores_lp[val] = float(lp)
        if scores_lp:
            max_lp = max(scores_lp.values())
            weights = {v: math.exp(lp - max_lp) for v, lp in scores_lp.items()}
            z = sum(weights.values())
            probs = {v: w / z for v, w in weights.items()}
            mean_val = sum(v * p for v, p in probs.items())
            downside_var = sum(p * ((mean_val - v) ** 2) for v, p in probs.items() if v < mean_val)
            ram = mean_val - math.sqrt(downside_var)
            return round(mean_val, 6), round(ram, 6)
    return None

