"""OpenAI-compatible frozen open-weight LLM client (vLLM / llama-server) with retries, logprobs, and telemetry."""

from __future__ import annotations

import inspect
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from core.schemas import SteeringConfig
from core.steering import build_serving_extras

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


@dataclass
class LLMCallResult:
    content: str
    reasoning_content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    logprobs: list[dict[str, Any]] = field(default_factory=list)
    truncated_thinking: bool = False
    recovered_from_truncation: bool = False


class LLMClient(Protocol):
    """Protocol implemented by both OpenAICompatClient and deterministic test mocks."""

    def complete(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> str:
        ...


class OpenAICompatClient:
    """HTTP client targeting Colab/Kaggle/A100 OpenAI-compatible servers (Inkling-2-Mini)."""

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        temperature: float = 0.6,
        top_p: float | None = 0.95,
        max_tokens: int = 8192,
        timeout_s: float = 600.0,
        max_retries: int = 3,
        steering_config: SteeringConfig | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "EMPTY")
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.steering_config = steering_config or SteeringConfig()

        # Thread-safe cumulative telemetry
        self._lock = threading.Lock()
        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_latency_s = 0.0

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.total_calls,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "sum_latency_s": round(self.total_latency_s, 3),
                "tok_per_s": round(self.total_completion_tokens / max(self.total_latency_s, 1e-6), 2),
            }

    def reset_stats(self) -> None:
        with self._lock:
            self.total_calls = 0
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_latency_s = 0.0

    def complete_with_meta(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        slot_id: int | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        reasoning_effort: str | float | None = None,
        auto_recover_truncation: bool = False,
        messages_override: list[dict[str, str]] | None = None,
    ) -> LLMCallResult:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        messages = messages_override or [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        eff_top_p = self.top_p if top_p is None else top_p
        if eff_top_p is not None:
            payload["top_p"] = eff_top_p
        if reasoning_effort is not None:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs is not None:
                payload["top_logprobs"] = top_logprobs

        payload.update(build_serving_extras(self.steering_config, json_mode=json_mode, slot_id=slot_id))

        t0 = time.perf_counter()
        last_exc: Exception | None = None
        data: dict[str, Any] | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 400:
                        # Gracefully strip optional server-specific fields if rejected
                        stripped = False
                        for opt_key in ("response_format", "id_slot", "cache_prompt", "top_logprobs", "logprobs", "chat_template_kwargs"):
                            if opt_key in payload:
                                payload.pop(opt_key, None)
                                stripped = True
                        if stripped:
                            resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    break
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (2**attempt), 10.0))

        if data is None:
            raise RuntimeError(f"LLM request failed after {self.max_retries} attempts: {last_exc}")

        latency = time.perf_counter() - t0
        choice0 = data["choices"][0]
        msg = choice0["message"]
        raw_content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")

        # Strip embedded <think>...</think> blocks if present in content
        cleaned = _THINK_TAG_RE.sub("", raw_content).strip()
        if not cleaned and raw_content.strip():
            # Unclosed <think> block or reasoning-only output
            if "</think>" in raw_content:
                cleaned = raw_content.split("</think>", 1)[1].strip()
            else:
                cleaned = raw_content.strip()

        truncated_thinking = (not cleaned) and bool(reasoning.strip())
        recovered = False

        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        lp_content = ((choice0.get("logprobs") or {}).get("content")) or []

        with self._lock:
            self.total_calls += 1
            self.total_prompt_tokens += p_tok
            self.total_completion_tokens += c_tok
            self.total_latency_s += latency

        # Layer-7 Budget-Forcing Truncation Recovery: force direct code emission via assistant prefix
        # (continue_final_message=True skips opening a new <|content_thinking|> block).
        if truncated_thinking and auto_recover_truncation and messages_override is None:
            rec_msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {
                    "role": "user",
                    "content": (
                        "Here is the end of your derivation:\n"
                        f"{reasoning[-2200:]}\n\n"
                        "Output ONLY the complete final Python code now."
                    ),
                },
                {"role": "assistant", "content": "```python\n"},
            ]
            rec_url = f"{self.base_url}/chat/completions"
            rec_payload: dict[str, Any] = {
                "model": self.model_id,
                "messages": rec_msgs,
                "temperature": 0.25,
                "max_tokens": 3072,
                "add_generation_prompt": False,
                "continue_final_message": True,
            }
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    rr = client.post(rec_url, headers=headers, json=rec_payload)
                    if rr.status_code == 200:
                        rdata = rr.json()
                        rtxt = str(rdata["choices"][0]["message"].get("content") or "")
                        if rtxt.strip():
                            cleaned = "```python\n" + rtxt
                            recovered = True
                            rusage = rdata.get("usage") or {}
                            with self._lock:
                                self.total_calls += 1
                                self.total_prompt_tokens += int(rusage.get("prompt_tokens", 0) or 0)
                                self.total_completion_tokens += int(rusage.get("completion_tokens", 0) or 0)
            except Exception:
                pass

        if not cleaned and reasoning:
            cleaned = reasoning

        return LLMCallResult(
            content=cleaned,
            reasoning_content=reasoning,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=round(latency, 4),
            logprobs=lp_content,
            truncated_thinking=truncated_thinking,
            recovered_from_truncation=recovered,
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        json_mode: bool = False,
        slot_id: int | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | float | None = None,
        auto_recover_truncation: bool = False,
    ) -> str:
        res = self.complete_with_meta(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            slot_id=slot_id,
            reasoning_effort=reasoning_effort,
            auto_recover_truncation=auto_recover_truncation,
        )
        return res.content


def call_llm(
    llm_client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    temperature: float | None = None,
    json_mode: bool = False,
    slot_id: int | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | float | None = None,
    auto_recover_truncation: bool = False,
) -> str:
    """Safely invoke any LLMClient, forwarding optional kwargs only if supported."""
    sig = inspect.signature(llm_client.complete)
    kwargs: dict[str, object] = {}
    if "temperature" in sig.parameters and temperature is not None:
        kwargs["temperature"] = temperature
    if "json_mode" in sig.parameters:
        kwargs["json_mode"] = json_mode
    if "slot_id" in sig.parameters and slot_id is not None:
        kwargs["slot_id"] = slot_id
    if "max_tokens" in sig.parameters and max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if "reasoning_effort" in sig.parameters and reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if "auto_recover_truncation" in sig.parameters and auto_recover_truncation:
        kwargs["auto_recover_truncation"] = True
    return llm_client.complete(system_prompt, user_prompt, **kwargs)  # type: ignore[arg-type]
