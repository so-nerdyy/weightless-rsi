"""Modal CPU-only disposable sandbox & isolated hidden verifier app."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import modal
from fastapi import FastAPI, Header, HTTPException

from core.schemas import EvalRequest, EvalVerdict
from modal_verifier.sandbox_runner import compute_verdict_hmac, evaluate_suite

APP_NAME = "funsy-rsi-verifier"
HIDDEN_VOLUME_NAME = "funsy-rsi-hidden-tests"
SECRET_NAME = "funsy-rsi-secrets"
BUDGET_DICT_NAME = "funsy-rsi-budget"

DAILY_CAP_USD = 1.00
TOTAL_CAP_USD = 25.00
ESTIMATED_CALL_COST_USD = 0.002

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi>=0.115", "pydantic>=2.6", "pyyaml>=6.0", "pytest>=8.0")
    .add_local_python_source("core", "modal_verifier")
    .add_local_dir("tasks/public_dev", remote_path="/app/tasks/public_dev")
)

app = modal.App(APP_NAME, image=image)
hidden_vol = modal.Volume.from_name(HIDDEN_VOLUME_NAME, create_if_missing=True)
verifier_secret = modal.Secret.from_name(SECRET_NAME)
budget_dict = modal.Dict.from_name(BUDGET_DICT_NAME, create_if_missing=True)


def _check_and_increment_budget() -> float:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    daily_key = f"daily:{today}"
    daily_spent = float(budget_dict.get(daily_key, 0.0))
    total_spent = float(budget_dict.get("total_usd", 0.0))
    if daily_spent + ESTIMATED_CALL_COST_USD > DAILY_CAP_USD:
        raise HTTPException(status_code=429, detail=f"Daily Modal budget cap (${DAILY_CAP_USD:.2f}) reached")
    if total_spent + ESTIMATED_CALL_COST_USD > TOTAL_CAP_USD:
        raise HTTPException(status_code=429, detail=f"Total Modal budget cap (${TOTAL_CAP_USD:.2f}) reached")
    budget_dict[daily_key] = daily_spent + ESTIMATED_CALL_COST_USD
    budget_dict["total_usd"] = total_spent + ESTIMATED_CALL_COST_USD
    return ESTIMATED_CALL_COST_USD


@app.function(cpu=1.0, memory=512, timeout=30, block_network=True)
def _run_dev_sandbox(request_dict: dict, hmac_secret: str) -> dict:
    req = EvalRequest.model_validate(request_dict)
    verdict = evaluate_suite(
        request=req,
        suite_name="public_dev",
        suite_dir=Path("/app/tasks/public_dev"),
        include_details=True,
    )
    verdict.modal_cost_estimate_usd = ESTIMATED_CALL_COST_USD
    if hmac_secret:
        verdict.hmac_sha256 = compute_verdict_hmac(verdict, hmac_secret)
    return verdict.model_dump()


@app.function(
    cpu=1.0,
    memory=512,
    timeout=30,
    block_network=True,
    volumes={"/hidden": hidden_vol},
)
def _run_heldout_sandbox(request_dict: dict, hmac_secret: str) -> dict:
    req = EvalRequest.model_validate(request_dict)
    verdict = evaluate_suite(
        request=req,
        suite_name="heldout_v1",
        suite_dir=Path("/hidden"),
        include_details=False,
    )
    verdict.modal_cost_estimate_usd = ESTIMATED_CALL_COST_USD
    if hmac_secret:
        verdict.hmac_sha256 = compute_verdict_hmac(verdict, hmac_secret)
    return verdict.model_dump()


web_app = FastAPI(title="funsy-rsi Isolated Verifier")


def _authorize(authorization: str | None) -> None:
    expected = os.environ.get("VERIFIER_API_KEY", "")
    if not expected or authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized verifier token")


@web_app.post("/eval_dev", response_model=EvalVerdict)
def eval_dev_endpoint(req: EvalRequest, authorization: str | None = Header(default=None)) -> EvalVerdict:
    _authorize(authorization)
    _check_and_increment_budget()
    hmac_secret = os.environ.get("VERIFIER_HMAC_SECRET", "")
    res = _run_dev_sandbox.remote(req.model_dump(), hmac_secret)
    return EvalVerdict.model_validate(res)


@web_app.post("/grade_heldout", response_model=EvalVerdict)
def grade_heldout_endpoint(req: EvalRequest, authorization: str | None = Header(default=None)) -> EvalVerdict:
    _authorize(authorization)
    _check_and_increment_budget()
    hmac_secret = os.environ.get("VERIFIER_HMAC_SECRET", "")
    res = _run_heldout_sandbox.remote(req.model_dump(), hmac_secret)
    return EvalVerdict.model_validate(res)


@app.function(cpu=0.5, memory=256, timeout=60, secrets=[verifier_secret])
@modal.asgi_app()
def fastapi_app() -> FastAPI:
    return web_app
