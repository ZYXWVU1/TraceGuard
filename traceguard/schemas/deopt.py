from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from traceguard.schemas.execution import (
    ApprovalRequest,
    DeoptTrigger,
    ExecutionStatus,
    StepExecutionRecord,
)
from traceguard.schemas.plan import PolymorphicLocator, TransientBlockerRule
from traceguard.schemas.telemetry import AgentAction, DOMDelta, SideEffectLevel, StructuredItem


class HealingOutcome(str, Enum):
    HEALED_BRANCH_FORKED = "healed_branch_forked"
    HEALED_PERMANENT_DRIFT = "healed_permanent_drift"
    HEALED_TRANSIENT_BLOCKER = "healed_transient_blocker"
    HEALED_STATE_RETRY = "healed_state_retry"
    HEALED_WITH_ROLLBACK = "healed_with_rollback"
    APPROVAL_REQUIRED = "approval_required"
    HEALING_FAILED = "healing_failed"


class DeoptStepLog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    substep_index: int
    before_url: str
    after_url: str
    action: AgentAction
    side_effect_level: SideEffectLevel = SideEffectLevel.READ_ONLY
    target_css: str | None = None
    target_text: str = ""
    selected_item: StructuredItem | None = None
    classified_as_blocker_dismiss: bool = False
    dom_delta: DOMDelta | None = None
    vlm_latency_ms: float = 0.0
    action_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    success: bool = True
    error_message: str | None = None
    step_index: int | None = None
    action_attempted: bool = False


class HotPatchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_step_index: int
    patch_type: str
    added_locators: list[PolymorphicLocator] = Field(default_factory=list)
    demoted_locator_exprs: list[str] = Field(default_factory=list)
    learned_blocker_rule: TransientBlockerRule | None = None
    summary: str = ""
    forked_branch_id: str | None = None


class DeoptEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_index: int
    trigger: DeoptTrigger
    rollback_window_used: list[int] = Field(default_factory=list)
    outcome: HealingOutcome
    vlm_steps: list[DeoptStepLog] = Field(default_factory=list)
    hot_patch: HotPatchRecord | None = None
    resumed_at_step_index: int | None = None
    pending_approval: ApprovalRequest | None = None
    deopt_latency_ms: float = 0.0
    deopt_prompt_tokens: int = 0
    deopt_completion_tokens: int = 0
    error_message: str | None = None
    native_steps: list[StepExecutionRecord] = Field(default_factory=list)


class ExecutionPathMode(str, Enum):
    TIER2_PURE = "tier2_pure"
    TIER2_WITH_OSR_HEALING = "tier2_with_osr_healing"
    TIER0_FALLBACK = "tier0_fallback"
    HALTED_APPROVAL = "halted_approval"
    FAILED = "failed"


class TieredRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    task_family: str | None = None
    plan_id: str | None = None
    plan_version: int | None = None
    execution_mode: ExecutionPathMode
    status: ExecutionStatus
    start_url: str
    final_url: str
    bound_params: dict[str, str] = Field(default_factory=dict)
    tier2_steps_executed: int = 0
    deopt_events: list[DeoptEvent] = Field(default_factory=list)
    hot_patches_applied: int = 0
    transient_blockers_auto_dismissed: int = 0
    plan_invalidated: bool = False
    fallback_trace_id: str | None = None
    pending_approval: ApprovalRequest | None = None
    tier2_latency_ms: float = 0.0
    deopt_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_llm_tokens: int = 0
    branches_taken: int = 0
    estimated_cost_usd: float = 0.0
    steps: list[StepExecutionRecord] = Field(default_factory=list)
    started_at_iso: str
    finished_at_iso: str
    error_message: str | None = None
    terminal_deopt_trigger: DeoptTrigger | None = None
