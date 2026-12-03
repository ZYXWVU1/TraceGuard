from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from traceguard.schemas.telemetry import ActionType, SideEffectLevel


class LocatorStrategy(str, Enum):
    ITEM_SEMANTIC_MATCH = "item_semantic_match"  # Resolve item via selection guards, then click its link/action
    DATA_TESTID = "data_testid"
    ID_CSS = "id_css"
    ARIA_ROLE = "aria_role"
    NAME_ATTR = "name_attr"
    RELATIVE_ANCHOR = "relative_anchor"
    STRUCTURAL_CSS = "structural_css"
    XPATH = "xpath"


class PolymorphicLocator(BaseModel):
    """Ranked fallback locator with runtime telemetry fields for Phase 3/4 re-ranking."""
    model_config = ConfigDict(extra="forbid")
    rank: int
    strategy: LocatorStrategy
    expr: str                                    # Strategy-specific selector or structured matcher spec
    action_text_hint: Optional[str] = None       # e.g., "View Details" when strategy == ITEM_SEMANTIC_MATCH
    stability_score: float = 1.0                 # Fraction of source traces where this locator matched identically
    hit_count: int = 0
    fail_count: int = 0


class GuardPhase(str, Enum):
    PRE = "pre"                  # Must hold on before_snapshot before executing action
    SELECTION = "selection"      # Must hold on candidate selected_item before clicking/acting on it
    POST = "post"                # Must hold on after_snapshot / DOMDelta after action settles


class GuardType(str, Enum):
    URL_PATTERN = "url_pattern"                      # Normalized path regex + constant query params
    ITEM_PRICE_EXTREMUM = "item_price_extremum"      # selected_item.price == min/max(visible prices)
    ITEM_RATING_EXTREMUM = "item_rating_extremum"    # selected_item.rating == max(visible ratings)
    ITEM_QUERY_RELEVANCE = "item_query_relevance"    # selected_item title/category matches lifted {{param}}
    ITEM_IN_STOCK = "item_in_stock"
    NUMERIC_LANDMARK_DELTA = "numeric_landmark_delta"  # DOMDelta.numeric_landmark_deltas[key] == expected_delta
    NUMERIC_LANDMARK_BOUND = "numeric_landmark_bound"  # numeric_landmarks[key] >= min_val (e.g., result_count >= 1)
    LANDMARK_VALUE = "landmark_value"                # landmark_texts[key] equals expected string or is present
    DOM_TRANSITION = "dom_transition"                # dom_hash_changed and/or url_changed


class GuardCondition(BaseModel):
    """Single deterministic, zero-token verifiable invariant."""
    model_config = ConfigDict(extra="forbid")
    guard_id: str
    phase: GuardPhase
    guard_type: GuardType
    description: str
    params: dict[str, Any] = Field(default_factory=dict)
    # Examples of params by guard_type:
    # - URL_PATTERN: {"path_regex": "^/product/[^/?#]+$", "required_query_params": {"sort": "price_asc"}}
    # - ITEM_PRICE_EXTREMUM: {"mode": "min", "item_type": "product_card"}
    # - ITEM_RATING_EXTREMUM: {"mode": "max", "item_type": "product_card"}
    # - ITEM_QUERY_RELEVANCE: {"param_name": "query", "match_fields": ["title", "category"]}
    # - NUMERIC_LANDMARK_DELTA: {"key": "cart_count", "expected_delta": 1.0, "tolerance": 1e-6}
    # - NUMERIC_LANDMARK_BOUND: {"key": "result_count", "min_value": 1.0}
    # - LANDMARK_VALUE: {"key": "toast", "expected_value": "Added to cart!", "presence_only": False}
    # - DOM_TRANSITION: {"require_dom_hash_changed": True, "require_url_changed": False}
    support_ratio: float = 1.0                       # 1.0 means held across 100% of compiled traces
    is_semantic: bool = True                         # True for business-semantic guards vs pure DOM guards
    falsified_count: int = 0                         # Incremented if counterexample validation rejects it


class GuardViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    guard_id: str
    phase: GuardPhase
    guard_type: GuardType
    is_semantic: bool
    message: str
    expected: Any = None
    actual: Any = None


class GuardEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passed: bool
    checked_count: int
    violations: list[GuardViolation] = Field(default_factory=list)


class ParameterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    param_type: str = "string"
    observed_values: list[str] = Field(default_factory=list)
    used_in_steps: list[int] = Field(default_factory=list)


class DataFlowEdge(BaseModel):
    """Directed dependency from producer_step -> consumer_step via a named browser/domain artifact."""
    model_config = ConfigDict(extra="forbid")
    producer_step: int
    consumer_step: int
    artifact: str                                    # e.g., "search_query", "sort_order", "result_list", "selected_item", "cart", "shipping_form"
    dependency_type: str = "data"                    # "data" | "navigation" | "state_mutation"


class StepDependencyGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_reads: dict[int, list[str]] = Field(default_factory=dict)
    step_writes: dict[int, list[str]] = Field(default_factory=dict)
    edges: list[DataFlowEdge] = Field(default_factory=list)


class BranchPredicateType(str, Enum):
    TEXT_CONTAINS = "text_contains"
    ELEMENT_DISABLED = "element_disabled"
    ELEMENT_EXISTS = "element_exists"
    URL_MATCHES = "url_matches"
    LANDMARK_EQUALS = "landmark_equals"


class BranchPredicate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    predicate_type: BranchPredicateType
    params: dict[str, Any] = Field(default_factory=dict)


class BranchActionStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    semantic_goal: str
    action_type: ActionType
    value_template: Optional[str] = None
    side_effect_level: SideEffectLevel = SideEffectLevel.READ_ONLY
    requires_human_approval: bool = False
    polymorphic_locators: list[PolymorphicLocator] = Field(default_factory=list)
    selection_guards: list[GuardCondition] = Field(default_factory=list)
    post_guards: list[GuardCondition] = Field(default_factory=list)


class ConditionalBranch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    branch_id: str
    description: str
    trigger_phase: GuardPhase = GuardPhase.PRE
    predicate: BranchPredicate
    branch_steps: list[BranchActionStep] = Field(default_factory=list)
    resume_at_step_index: int
    hit_count: int = 0


class CompiledStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_index: int
    semantic_goal: str                               # Human-readable goal synthesized for Phase 4 local VLM prompt
    action_type: ActionType
    value_template: Optional[str] = None             # Constant string or parameterized template e.g. "{{query}}"
    bound_param_names: list[str] = Field(default_factory=list)
    side_effect_level: SideEffectLevel = SideEffectLevel.READ_ONLY
    requires_human_approval: bool = False            # True iff side_effect_level == IRREVERSIBLE_COMMIT
    polymorphic_locators: list[PolymorphicLocator] = Field(default_factory=list)
    pre_guards: list[GuardCondition] = Field(default_factory=list)
    selection_guards: list[GuardCondition] = Field(default_factory=list)
    post_guards: list[GuardCondition] = Field(default_factory=list)
    branches: list[ConditionalBranch] = Field(default_factory=list)


class CompilationStats(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_trace_count: int
    raw_steps_total: int
    pruned_steps_total: int
    compiled_step_count: int
    lifted_parameter_count: int
    total_guards_mined: int
    semantic_guards_mined: int
    total_locators_synthesized: int


class TransientBlockerRule(BaseModel):
    """A learned control for dismissing a recurring overlay."""

    model_config = ConfigDict(extra="forbid")
    rule_id: str
    url_path_regex: str = ".*"
    dismiss_locator_strategy: LocatorStrategy
    dismiss_locator_expr: str
    dismiss_text_hint: str | None = None
    hit_count: int = 1


class CompiledPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    task_family: str
    version: int = 1
    created_at_iso: str
    source_trace_ids: list[str] = Field(default_factory=list)
    start_url_path: str = "/"
    parameters: list[ParameterSpec] = Field(default_factory=list)
    steps: list[CompiledStep] = Field(default_factory=list)
    dependency_graph: StepDependencyGraph = Field(default_factory=StepDependencyGraph)
    stats: CompilationStats
    transient_blockers: list[TransientBlockerRule] = Field(default_factory=list)
    deopt_count: int = 0
    is_invalidated: bool = False
