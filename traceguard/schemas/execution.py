from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from traceguard.schemas.plan import GuardEvalResult, GuardPhase, GuardViolation, LocatorStrategy
from traceguard.schemas.telemetry import ActionType, DOMDelta, SideEffectLevel, StructuredItem


class ExecutionStatus(str, Enum):
    SUCCESS = "success"
    DEOPT_REQUIRED = "deopt_required"
    APPROVAL_REQUIRED = "approval_required"
    FAILED = "failed"


class DeoptReason(str, Enum):
    PRE_GUARD_VIOLATION = "pre_guard_violation"
    LOCATOR_NOT_FOUND = "locator_not_found"
    SELECTION_GUARD_VIOLATION = "selection_guard_violation"
    ACTION_EXECUTION_ERROR = "action_execution_error"
    POST_GUARD_VIOLATION = "post_guard_violation"


class DeoptTrigger(BaseModel):
    """Live state and guard violations for the Phase 4 handoff."""

    model_config = ConfigDict(extra="forbid")
    failed_step_index: int
    failed_phase: GuardPhase
    reason: DeoptReason
    semantic_goal: str
    current_url: str
    current_dom_hash: str
    violations: list[GuardViolation] = Field(default_factory=list)
    recommended_rollback_window: list[int] = Field(default_factory=list)
    error_message: str = ""
    branch_id: str | None = None


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    task_family: str
    step_index: int
    semantic_goal: str
    action_type: ActionType
    current_url: str
    side_effect_level: SideEffectLevel
    target_text: str = ""
    bound_params: dict[str, str] = Field(default_factory=dict)
    numeric_landmarks: dict[str, float] = Field(default_factory=dict)


class LocatorAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rank: int
    strategy: LocatorStrategy
    expr: str
    matched: bool
    latency_ms: float
    error: str | None = None


class StepExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_index: int
    semantic_goal: str
    action_type: ActionType
    rendered_value: str | None = None
    side_effect_level: SideEffectLevel = SideEffectLevel.READ_ONLY
    approval_required: bool = False
    approval_granted: bool | None = None
    before_url: str
    after_url: str | None = None
    matched_locator_strategy: LocatorStrategy | None = None
    matched_locator_expr: str | None = None
    locator_attempts: list[LocatorAttempt] = Field(default_factory=list)
    selected_item: StructuredItem | None = None
    pre_guard_result: GuardEvalResult | None = None
    selection_guard_result: GuardEvalResult | None = None
    post_guard_result: GuardEvalResult | None = None
    dom_delta: DOMDelta | None = None
    step_latency_ms: float = 0.0
    success: bool = False
    error_message: str | None = None
    action_attempted: bool = False
    before_dom_hash: str | None = None


class RouteMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    task_family: str
    version: int
    confidence: float
    extracted_params: dict[str, str] = Field(default_factory=dict)
    matched_reason: str = ""


class ExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    plan_id: str
    task_family: str
    plan_version: int
    start_url: str
    final_url: str
    bound_params: dict[str, str] = Field(default_factory=dict)
    status: ExecutionStatus
    llm_tokens_used: int = 0
    total_latency_ms: float
    started_at_iso: str
    finished_at_iso: str
    steps_executed: int = 0
    steps_total: int = 0
    steps: list[StepExecutionRecord] = Field(default_factory=list)
    deopt_trigger: DeoptTrigger | None = None
    pending_approval: ApprovalRequest | None = None
    locator_cache_updated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
