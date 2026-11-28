"""OpenAI-compatible frozen open-weight LLM client (vLLM / llama-server)."""

from __future__ import annotations

import os
from typing import Protocol

import httpx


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
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "EMPTY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def complete(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        content = choice.get("content") or choice.get("reasoning_content") or ""
        return str(content)
