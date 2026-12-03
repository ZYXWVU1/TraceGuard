from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ActionType(str, Enum):
    CLICK = "click"
    FILL = "fill"
    SELECT_OPTION = "select_option"
    PRESS_KEY = "press_key"
    SCROLL = "scroll"
    WAIT = "wait"
    DONE = "done"
    FAIL = "fail"


class SideEffectLevel(str, Enum):
    """Deterministic side-effect classification for Phase 4 safety interlocks."""
    READ_ONLY = "read_only"                    # search, filter, sort, view details, scroll
    REVERSIBLE_WRITE = "reversible_write"      # add/remove cart item, fill form inputs
    IRREVERSIBLE_COMMIT = "irreversible_commit"  # place order, pay, delete account/data


class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float
    y: float
    width: float
    height: float


class RelativeAnchor(BaseModel):
    """Spatial and structural neighbors for Phase 2 polymorphic locators."""
    model_config = ConfigDict(extra="forbid")
    relation: str          # "label_for" | "parent_heading" | "near_text" | "item_container"
    anchor_text: str       # trimmed, max 80 chars
    distance_px: Optional[float] = None


class ElementFingerprint(BaseModel):
    """Multi-dimensional DOM & visual fingerprint captured at observation time."""
    model_config = ConfigDict(extra="forbid")
    som_id: int
    tag: str
    role: Optional[str] = None
    aria_label: Optional[str] = None
    name_attr: Optional[str] = None
    id_attr: Optional[str] = None
    data_testid: Optional[str] = None
    data_side_effect: Optional[str] = None
    classes: list[str] = Field(default_factory=list)
    text: str = ""                     # trimmed innerText / value / placeholder (max 120 chars)
    input_type: Optional[str] = None
    href: Optional[str] = None
    css_selector: str                  # shortest unique CSS selector
    xpath: str                         # full structural XPath
    bbox: BoundingBox
    is_visible: bool = True
    is_enabled: bool = True
    parent_item_id: Optional[str] = None  # links element to enclosing StructuredItem.item_id
    relative_anchors: list[RelativeAnchor] = Field(default_factory=list)


class StructuredItem(BaseModel):
    """
    Semantic business entity extracted from list cards, product detail views, or cart rows.
    Enables Phase 2 Multi-Trace Invariant Inference (e.g., selected_item.price == min(visible_prices))
    and zero-token Silent Failure Detection.
    """
    model_config = ConfigDict(extra="forbid")
    item_id: str                       # e.g., "prod_kb_01" or generated fallback key
    item_type: str                     # e.g., "product_card", "product_detail", "cart_row"
    title: str
    category: Optional[str] = None
    price: Optional[float] = None
    rating: Optional[float] = None
    quantity: Optional[int] = None
    in_stock: Optional[bool] = None
    position_index: int = 0            # 0-based visual reading order on page
    attributes: dict[str, Any] = Field(default_factory=dict)
    associated_som_ids: list[int] = Field(default_factory=list)


class PageSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str
    title: str
    dom_hash: str                      # SHA-256 hex of normalized interactive DOM + landmarks
    viewport_width: int
    viewport_height: int
    interactive_elements: list[ElementFingerprint] = Field(default_factory=list)
    structured_items: list[StructuredItem] = Field(default_factory=list)
    axtree_summary: str = ""           # compact accessibility tree summary (max 60 lines)
    landmark_texts: dict[str, str] = Field(default_factory=dict)
    numeric_landmarks: dict[str, float] = Field(default_factory=dict)
    # Example numeric_landmarks: {"cart_count": 1.0, "cart_total": 49.99, "result_count": 4.0}
    visible_text_tokens: list[str] = Field(default_factory=list)
    screenshot_path: Optional[str] = None
    som_screenshot_path: Optional[str] = None
    timestamp_ms: int


class DOMDelta(BaseModel):
    """Deterministic state transition between before_snapshot and after_snapshot."""
    model_config = ConfigDict(extra="forbid")
    url_changed: bool
    prev_url: str
    new_url: str
    dom_hash_changed: bool
    added_element_count: int
    removed_element_count: int
    added_text_snippets: list[str] = Field(default_factory=list)    # capped at 30
    removed_text_snippets: list[str] = Field(default_factory=list)  # capped at 30
    landmark_changes: dict[str, dict[str, Optional[str]]] = Field(default_factory=dict)
    numeric_landmark_deltas: dict[str, float] = Field(default_factory=dict)
    # Example numeric_landmark_deltas: {"cart_count": 1.0, "cart_total": 49.99}


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_type: ActionType
    target_som_id: Optional[int] = None
    value: Optional[str] = None        # text for fill, option label/value for select_option, key, direction
    reasoning: str = ""


class TraceStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_index: int
    before_url: str
    before_dom_hash: str
    before_screenshot_path: Optional[str] = None
    before_som_screenshot_path: Optional[str] = None
    before_structured_items: list[StructuredItem] = Field(default_factory=list)  # capped at 50 items
    action: AgentAction
    side_effect_level: SideEffectLevel = SideEffectLevel.READ_ONLY
    target_fingerprint: Optional[ElementFingerprint] = None
    selected_item: Optional[StructuredItem] = None  # resolved entity acted upon in this step
    after_url: str
    after_dom_hash: str
    dom_delta: DOMDelta
    vlm_latency_ms: float
    action_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    success: bool = True
    error_message: Optional[str] = None


class TraceStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    MAX_STEPS_EXCEEDED = "max_steps_exceeded"


class RawTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str
    task_family: Optional[str] = None  # e.g., "add_cheapest_to_cart" for Phase 2 multi-trace grouping
    task_params: dict[str, str] = Field(default_factory=dict)  # e.g., {"query": "keyboard"}
    instruction: str
    start_url: str
    vlm_backend: str                   # e.g., "mock" or "openai:gpt-4o-mini"
    started_at_iso: str
    finished_at_iso: str
    status: TraceStatus
    final_answer: Optional[str] = None
    total_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    steps: list[TraceStep] = Field(default_factory=list)
