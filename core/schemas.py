"""Pydantic v2 data schemas for the funsy-rsi closed-loop RSI stack."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class EditSpec(BaseModel):
    file_path: str
    intent: str
    falsifiable_prediction: str
    target_tasks: list[str] = Field(default_factory=list)


class ChangeManifest(BaseModel):
    iter_id: int
    node_id: str
    parent_node_id: str | None = None
    base_git_sha: str
    candidate_git_sha: str | None = None
    root_cause_tag: str
    edits: list[EditSpec] = Field(default_factory=list)
    outcome: Literal["pending", "promoted", "partial_rollback", "full_rollback"] = "pending"
    rolled_back_files: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class PreflightProbe(BaseModel):
    type: Literal["python_import", "file_exists", "cmd_exit_zero"]
    target: str | None = None
    cmd: list[str] = Field(default_factory=list)
    timeout_s: int = 5


class SkillStats(BaseModel):
    uses: int = 0
    passes_when_used: int = 0
    staleness_failures: int = 0


class SkillProfile(BaseModel):
    skill_id: str
    version: int = 1
    status: Literal["active", "stale", "repairing", "retired"] = "active"
    created_git_sha: str = "seed"
    last_verified_at: str = Field(default_factory=utc_now_iso)
    stats: SkillStats = Field(default_factory=SkillStats)
    preflight_probes: list[PreflightProbe] = Field(default_factory=list)


class SkillBundle(BaseModel):
    skill_id: str
    skill_md: str
    profile: SkillProfile
    helper_path: str | None = None


class PolicyAuditResult(BaseModel):
    passed: bool
    violations: list[str] = Field(default_factory=list)


class TaskEvalDetail(BaseModel):
    task_id: str
    category: str
    passed: bool
    score: float
    duration_s: float = 0.0
    stderr: str = ""


class EvalRequest(BaseModel):
    node_id: str
    parent_node_id: str | None = None
    git_sha: str
    solutions: dict[str, str]
    parent_category_scores: dict[str, float] = Field(default_factory=dict)
    parent_aggregate_score: float | None = None
    non_regression_tolerance: float = 0.0


class EvalVerdict(BaseModel):
    node_id: str
    suite: str
    policy_audit: PolicyAuditResult
    aggregate_score: float
    parent_score: float | None = None
    category_scores: dict[str, float] = Field(default_factory=dict)
    regression_detected: bool = False
    promotion_allowed: bool = False
    modal_cost_estimate_usd: float = 0.0
    hmac_sha256: str = ""
    details: list[TaskEvalDetail] = Field(default_factory=list)


class HarnessNode(BaseModel):
    node_id: str
    parent_id: str | None = None
    git_sha: str
    manifest_path: str | None = None
    dev_score: float
    heldout_score: float
    category_scores: dict[str, float] = Field(default_factory=dict)
    heldout_hmac: str = ""
    kaggle_k3_pass_rate: float | None = None
    visits: int = 1
    status: Literal["promoted", "rejected", "archived"] = "promoted"
    created_at: str = Field(default_factory=utc_now_iso)


class RejectionEntry(BaseModel):
    edit_hash: str
    node_id: str
    parent_node_id: str | None = None
    root_cause_tag: str
    file_paths: list[str] = Field(default_factory=list)
    reason: str
    created_at: str = Field(default_factory=utc_now_iso)


class SkillConsolidationSummary(BaseModel):
    pruned_skills: list[str] = Field(default_factory=list)
    repaired_skills: list[str] = Field(default_factory=list)
    active_skills: list[str] = Field(default_factory=list)


class BatchRegressionReport(BaseModel):
    git_sha: str
    model_id: str
    rollouts_k: int
    dev_pass_at_1: float
    dev_pass_all_k: float
    heldout_mean_score: float
    heldout_min_score: float
    non_regression_gate: Literal["pass", "fail"]
    skill_consolidation: SkillConsolidationSummary
    created_at: str = Field(default_factory=utc_now_iso)
