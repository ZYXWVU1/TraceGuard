from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from playwright.async_api import Page, async_playwright

from traceguard.schemas.telemetry import (
    ActionType,
    AgentAction,
    ElementFingerprint,
    PageSnapshot,
    RawTrace,
    StructuredItem,
    TraceStatus,
    TraceStep,
)
from traceguard.storage.trace_store import TraceStore
from traceguard.vlm.base import BaseVLMClient, VLMResponse

from .actions import classify_side_effect, execute_action
from .observer import Observer, compute_dom_delta

ActionGate = Callable[
    [Page, PageSnapshot, AgentAction, ElementFingerprint | None, int], Awaitable[bool],
]
TraceStepCallback = Callable[[TraceStep], Awaitable[None]]


def _select_item(
    snapshot: PageSnapshot, action: AgentAction, target: ElementFingerprint | None
) -> StructuredItem | None:
    if target is None:
        return None
    items = snapshot.structured_items
    if target.parent_item_id:
        for item in items:
            if item.item_id == target.parent_item_id:
                return item
    for item in items:
        if target.som_id in item.associated_som_ids:
            return item
    if (len(items) == 1 and items[0].item_type == "product_detail"
            and action.action_type == ActionType.CLICK and target.id_attr == "add-to-cart-btn"):
        return items[0]
    return None


class Tier0Interpreter:
    def __init__(
        self, observer: Observer, vlm_client: BaseVLMClient, trace_store: TraceStore,
        max_steps: int = 18, *, navigation_timeout_ms: int = 10_000,
        action_gate: ActionGate | None = None, fast_mode: bool = False,
        settle_delay_s: float = 0.15,
    ) -> None:
        self.observer = observer
        self.vlm_client = vlm_client
        self.trace_store = trace_store
        self.max_steps = max_steps
        self.navigation_timeout_ms = navigation_timeout_ms
        self.action_gate = action_gate
        self.fast_mode = fast_mode
        self.settle_delay_s = settle_delay_s

    async def _apply(
        self, page: Page, before: PageSnapshot, response: VLMResponse,
        trace_id: str, index: int,
    ) -> TraceStep:
        action = response.action
        target = next(
            (fp for fp in before.interactive_elements if fp.som_id == action.target_som_id), None
        )
        selected_item = _select_item(before, action, target)
        side_effect = classify_side_effect(action, target)
        after = before
        latency = 0.0
        error = None

        if action.action_type == ActionType.FAIL:
            error = action.value or action.reasoning or "The model reported failure"
        elif action.action_type != ActionType.DONE:
            started = perf_counter()
            try:
                if action.target_som_id is not None and target is None:
                    raise ValueError(f"Unknown target SoM ID {action.target_som_id}")
                if self.action_gate and not await self.action_gate(page, before, action, target, index):
                    raise PermissionError("Human approval required")
                await execute_action(
                    page, action, target, strict_target=self.action_gate is not None,
                    settle_delay_s=self.settle_delay_s,
                )
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            latency = (perf_counter() - started) * 1000
            try:
                after = await self.observer.observe(
                    page, trace_id, index, save_artifacts=False, fast_mode=self.fast_mode,
                )
            except Exception as exc:
                if error is None:
                    error = f"Post-action observation failed: {exc}"

        return TraceStep(
            step_index=index, before_url=before.url, before_dom_hash=before.dom_hash,
            before_screenshot_path=before.screenshot_path,
            before_som_screenshot_path=before.som_screenshot_path,
            before_structured_items=before.structured_items[:50],
            action=action, side_effect_level=side_effect, target_fingerprint=target,
            selected_item=selected_item, after_url=after.url, after_dom_hash=after.dom_hash,
            dom_delta=compute_dom_delta(before, after), vlm_latency_ms=response.latency_ms,
            action_latency_ms=latency, prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens, success=error is None, error_message=error,
            estimated_cost_usd=self.vlm_client.response_cost_usd(response),
        )

    async def _explore(
        self, page: Page, trace: RawTrace, step_callback: TraceStepCallback | None = None,
    ) -> tuple[TraceStatus, str | None]:
        for index in range(self.max_steps):
            before = await self.observer.observe(page, trace.trace_id, index, fast_mode=self.fast_mode)
            started = perf_counter()
            try:
                response = await self.vlm_client.decide_next_action(
                    trace.instruction, before, trace.steps,
                    task_family=trace.task_family, task_params=trace.task_params,
                )
            except Exception as exc:
                response = VLMResponse(
                    AgentAction(action_type=ActionType.FAIL, reasoning=f"VLM request failed: {exc}"),
                    0, 0, (perf_counter() - started) * 1000, "",
                )
            step = await self._apply(page, before, response, trace.trace_id, index)
            trace.steps.append(step)
            if step_callback is not None:
                await step_callback(step)
            if not step.success:
                return TraceStatus.FAILED, step.error_message
            if step.action.action_type == ActionType.DONE:
                return TraceStatus.SUCCESS, step.action.value or step.action.reasoning or None
        return TraceStatus.MAX_STEPS_EXCEEDED, f"Reached the {self.max_steps}-step limit"

    def _new_trace(
        self, instruction: str, start_url: str, task_family: str | None,
        task_params: dict[str, str] | None,
    ) -> RawTrace:
        started_at = datetime.now(UTC).isoformat()
        return RawTrace(
            trace_id=str(uuid4()), task_family=task_family, task_params=task_params or {},
            instruction=instruction, start_url=start_url, vlm_backend=self.vlm_client.backend_name,
            started_at_iso=started_at, finished_at_iso=started_at, status=TraceStatus.FAILED,
            total_latency_ms=0.0, total_prompt_tokens=0, total_completion_tokens=0,
        )

    async def run_on_page(
        self, page: Page, instruction: str, task_family: str | None = None,
        task_params: dict[str, str] | None = None, *,
        step_callback: TraceStepCallback | None = None,
    ) -> RawTrace:
        """Explore an already-loaded page without replacing its browser context."""
        started = perf_counter()
        trace = self._new_trace(instruction, page.url, task_family, task_params)
        trace.status, trace.final_answer = await self._explore(page, trace, step_callback)
        return self._finish_trace(trace, started)

    async def run(
        self, instruction: str, start_url: str, task_family: str | None = None,
        task_params: dict[str, str] | None = None, headless: bool = True,
    ) -> RawTrace:
        started = perf_counter()
        trace = self._new_trace(instruction, start_url, task_family, task_params)
        try:
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(
                    headless=headless, timeout=self.navigation_timeout_ms,
                )
                try:
                    page = await browser.new_page(viewport={"width": 1280, "height": 800})
                    page.set_default_navigation_timeout(self.navigation_timeout_ms)
                    await page.goto(start_url, wait_until="domcontentloaded")
                    trace.status, trace.final_answer = await self._explore(page, trace)
                finally:
                    await browser.close()
        except Exception as exc:
            trace.status = TraceStatus.FAILED
            trace.final_answer = str(exc) or type(exc).__name__
        return self._finish_trace(trace, started)

    def _finish_trace(self, trace: RawTrace, started: float) -> RawTrace:
        trace.finished_at_iso = datetime.now(UTC).isoformat()
        trace.total_latency_ms = (perf_counter() - started) * 1000
        trace.total_prompt_tokens = sum(step.prompt_tokens for step in trace.steps)
        trace.total_completion_tokens = sum(step.completion_tokens for step in trace.steps)
        self.trace_store.save_trace(trace)
        return trace
