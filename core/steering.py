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
