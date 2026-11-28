"""Verifier client implementations: remote Modal HTTPS and local sandbox dry-run."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import httpx

from core.schemas import EvalRequest, EvalVerdict
from modal_verifier.sandbox_runner import compute_verdict_hmac, evaluate_suite, verify_verdict_hmac


class VerifierClient(Protocol):
    def eval_dev(self, request: EvalRequest) -> EvalVerdict:
        ...

    def grade_heldout(self, request: EvalRequest) -> EvalVerdict:
        ...


class ModalVerifierClient:
    """Authenticated HTTPS client for the isolated Modal CPU verifier."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        hmac_secret: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.environ["MODAL_VERIFIER_URL"]).rstrip("/")
        self.api_key = api_key or os.environ["VERIFIER_API_KEY"]
        self.hmac_secret = hmac_secret if hmac_secret is not None else os.environ.get("VERIFIER_HMAC_SECRET", "")
        self.timeout_s = timeout_s

    def _post(self, endpoint: str, request: EvalRequest) -> EvalVerdict:
        url = f"{self.base_url}{endpoint}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=request.model_dump())
            resp.raise_for_status()
            verdict = EvalVerdict.model_validate(resp.json())

        if self.hmac_secret and not verify_verdict_hmac(verdict, self.hmac_secret):
            raise ValueError("Invalid HMAC-SHA256 signature on EvalVerdict from Modal verifier")
        return verdict

    def eval_dev(self, request: EvalRequest) -> EvalVerdict:
        return self._post("/eval_dev", request)

    def grade_heldout(self, request: EvalRequest) -> EvalVerdict:
        return self._post("/grade_heldout", request)


class LocalSandboxVerifier:
    """Zero-credit local dry-run verifier using modal_verifier/sandbox_runner.py."""

    def __init__(
        self,
        dev_dir: Path,
        heldout_dir: Path,
        hmac_secret: str = "local-dev-secret",
    ) -> None:
        self.dev_dir = dev_dir
        self.heldout_dir = heldout_dir
        self.hmac_secret = hmac_secret

    def eval_dev(self, request: EvalRequest) -> EvalVerdict:
        verdict = evaluate_suite(
            request=request,
            suite_name="public_dev",
            suite_dir=self.dev_dir,
            include_details=True,
        )
        verdict.hmac_sha256 = compute_verdict_hmac(verdict, self.hmac_secret)
        return verdict

    def grade_heldout(self, request: EvalRequest) -> EvalVerdict:
        verdict = evaluate_suite(
            request=request,
            suite_name="heldout_v1",
            suite_dir=self.heldout_dir,
            include_details=False,
        )
        verdict.hmac_sha256 = compute_verdict_hmac(verdict, self.hmac_secret)
        return verdict
