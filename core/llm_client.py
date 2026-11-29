"""OpenAI-compatible frozen open-weight LLM client (vLLM / llama-server)."""

from __future__ import annotations

import inspect
import os
from typing import Protocol

import httpx

from core.schemas import SteeringConfig
from core.steering import build_serving_extras


class LLMClient(Protocol):
    """Protocol implemented by both OpenAICompatClient and deterministic test mocks."""

    def complete(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> str:
        ...


class OpenAICompatClient:
    """HTTP client targeting Colab/Kaggle OpenAI-compatible servers (Inkling-2-Mini)."""

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_s: float = 240.0,
        steering_config: SteeringConfig | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "EMPTY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.steering_config = steering_config or SteeringConfig()

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        json_mode: bool = False,
        slot_id: int | None = None,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
        }
        payload.update(build_serving_extras(self.steering_config, json_mode=json_mode, slot_id=slot_id))

        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and "response_format" in payload:
                payload.pop("response_format", None)
                resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        content = choice.get("content") or choice.get("reasoning_content") or ""
        return str(content)


def call_llm(
    llm_client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    temperature: float | None = None,
    json_mode: bool = False,
    slot_id: int | None = None,
) -> str:
    """Safely invoke any LLMClient, forwarding json_mode/slot_id only if supported."""
    sig = inspect.signature(llm_client.complete)
    kwargs: dict[str, object] = {}
    if "temperature" in sig.parameters and temperature is not None:
        kwargs["temperature"] = temperature
    if "json_mode" in sig.parameters:
        kwargs["json_mode"] = json_mode
    if "slot_id" in sig.parameters and slot_id is not None:
        kwargs["slot_id"] = slot_id
    return llm_client.complete(system_prompt, user_prompt, **kwargs)  # type: ignore[arg-type]
