"""Quick empirical probe verifying llama-server chat_template_kwargs.reasoning_effort and Judgment Distribution."""

from __future__ import annotations

import time

from core.llm_client import OpenAICompatClient
from core.schemas import SteeringConfig
from core.steering import judgment_distribution_score


def main() -> None:
    client = OpenAICompatClient(
        model_id="thinkingmachines/Inkling-2-Mini",
        base_url="http://127.0.0.1:8000/v1",
        temperature=0.7,
        top_p=0.95,
        max_tokens=2048,
        steering_config=SteeringConfig(enabled=True, cache_prompt_slots=True),
    )

    prompt = (
        "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
        "that merges overlapping or touching integer intervals in O(N log N) time. Output only a ```python ... ``` block."
    )
    for eff in ["none", "low", 0.4, "medium"]:
        t0 = time.perf_counter()
        res = client.complete_with_meta(
            system_prompt="You are a concise Python engineer.",
            user_prompt=prompt,
            reasoning_effort=eff,
        )
        dt = time.perf_counter() - t0
        print(
            f"[effort={eff!r}] dt={dt:.2f}s comp_tok={res.completion_tokens} "
            f"reasoning_chars={len(res.reasoning_content)} content_chars={len(res.content)}"
        )

    # Test instant Judgment Distribution with reasoning_effort="none"
    t0 = time.perf_counter()
    res_j = client.complete_with_meta(
        system_prompt="Output ONLY a single digit 1, 2, 3, 4, or 5.",
        user_prompt="Rate correctness of `def add(a, b): return a + b` for adding two numbers (1-5):",
        temperature=0.0,
        max_tokens=8,
        logprobs=True,
        top_logprobs=10,
        reasoning_effort="none",
    )
    dt = time.perf_counter() - t0
    jd = judgment_distribution_score(res_j.logprobs)
    print(f"[JD effort=none] dt={dt:.2f}s raw={res_j.content!r} lp_len={len(res_j.logprobs)} JD(mean,RAM)={jd}")


if __name__ == "__main__":
    main()
