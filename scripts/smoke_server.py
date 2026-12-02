"""Quick smoke probe for Inkling-2-Mini llama-server: throughput, reasoning format, logprobs, JSON mode."""

from __future__ import annotations

import json
import time

from core.llm_client import OpenAICompatClient
from core.schemas import SteeringConfig
from core.steering import judgment_distribution_score


def main() -> None:
    client = OpenAICompatClient(
        model_id="thinkingmachines/Inkling-2-Mini",
        base_url="http://127.0.0.1:8000/v1",
        temperature=0.6,
        max_tokens=1024,
        steering_config=SteeringConfig(enabled=True, json_grammar_for_evolver=True, cache_prompt_slots=True),
    )

    t0 = time.perf_counter()
    res = client.complete_with_meta(
        system_prompt="You are a concise Python engineer. Output only a ```python ... ``` block.",
        user_prompt="Write a function `fib(n: int) -> int` returning the n-th Fibonacci number iteratively.",
        slot_id=0,
    )
    dt = time.perf_counter() - t0
    print(f"[1. Coding smoke] dt={dt:.2f}s prompt_tok={res.prompt_tokens} comp_tok={res.completion_tokens} tok/s={res.completion_tokens/max(dt,1e-6):.1f}")
    print("  reasoning len:", len(res.reasoning_content), "content preview:", repr(res.content[:200]))

    res_json = client.complete_with_meta(
        system_prompt="Return ONLY JSON: {\"ok\": true, \"sum\": 42}",
        user_prompt="Compute 20 + 22 in JSON.",
        temperature=0.0,
        max_tokens=128,
        json_mode=True,
        slot_id=0,
    )
    print("[2. JSON mode]", repr(res_json.content[:200]))

    res_lp = client.complete_with_meta(
        system_prompt="Output ONLY a single integer digit from 1 to 5.",
        user_prompt="Rate the quality of `def add(a, b): return a + b` from 1 to 5:",
        temperature=0.0,
        max_tokens=16,
        logprobs=True,
        top_logprobs=10,
        slot_id=0,
    )
    jd = judgment_distribution_score(res_lp.logprobs)
    print("[3. Logprobs / Judgment Dist]", "raw=", repr(res_lp.content), "lp_len=", len(res_lp.logprobs), "JD(mean,RAM)=", jd)


if __name__ == "__main__":
    main()
