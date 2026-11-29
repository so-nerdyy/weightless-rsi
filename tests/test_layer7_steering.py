from core.llm_client import call_llm
from core.schemas import SteeringConfig
from core.steering import (
    asa_abstention_gate,
    build_serving_extras,
    compute_dim_vector,
    gcad_attention_delta,
    orthogonalize_schema_vector,
)


def test_asa_dim_orthogonalization_and_abstention():
    v_b = compute_dim_vector([[2.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])
    assert v_b == [2.0, 0.0, 0.0]

    v_s_orth = orthogonalize_schema_vector([3.0, 4.0, -1.0], v_b)
    dot_vb = sum(a * b for a, b in zip(v_s_orth, v_b))
    assert abs(dot_vb) < 1e-9
    assert v_s_orth == [0.0, 4.0, -1.0]

    assert asa_abstention_gate(0.80, 0.65, 0.35) == "rescue"
    assert asa_abstention_gate(0.20, 0.65, 0.35) == "suppress"
    assert asa_abstention_gate(0.50, 0.65, 0.35) == "abstain"


def test_gcad_gating_and_serving_extras():
    aligned = gcad_attention_delta([1.0, 0.0], [1.0, 0.0], [2.0, 4.0], alpha=0.5)
    assert aligned == [1.0, 2.0]

    orthogonal = gcad_attention_delta([0.0, 1.0], [1.0, 0.0], [2.0, 4.0], alpha=0.5)
    assert orthogonal == [0.0, 0.0]

    cfg = SteeringConfig(enabled=True, json_grammar_for_evolver=True, cache_prompt_slots=True)
    extras = build_serving_extras(cfg, json_mode=True, slot_id=0)
    assert extras == {"response_format": {"type": "json_object"}, "cache_prompt": True, "id_slot": 0}


def test_call_llm_respects_mock_signature():
    class SimpleMock:
        def complete(self, system_prompt: str, user_prompt: str, temperature=None) -> str:
            return "ok_simple"

    class ExtendedMock:
        def complete(self, system_prompt: str, user_prompt: str, temperature=None, json_mode=False, slot_id=None) -> str:
            return f"ok_json={json_mode}_slot={slot_id}"

    assert call_llm(SimpleMock(), "s", "u", json_mode=True, slot_id=1) == "ok_simple"
    assert call_llm(ExtendedMock(), "s", "u", json_mode=True, slot_id=1) == "ok_json=True_slot=1"
