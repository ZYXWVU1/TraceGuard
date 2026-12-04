from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from traceguard.core.actions import classify_side_effect, execute_action
from traceguard.core.observer import Observer
from traceguard.runtime.hot_patcher import is_blocker_dismiss_element, is_safe_dismiss_target
from traceguard.runtime.param_binder import render_value_template, validate_params
from traceguard.schemas.benchmark import PlanInvalidation
from traceguard.schemas.deopt import DeoptStepLog
from traceguard.schemas.execution import DeoptReason, DeoptTrigger
from traceguard.schemas.plan import CompiledPlan, CompiledStep, GuardPhase, LocatorStrategy
from traceguard.schemas.telemetry import ActionType, AgentAction, SideEffectLevel
from traceguard.vlm.base import BaseVLMClient

Emit = Callable[[dict], Awaitable[None]]
_STATIC_STRATEGIES = {LocatorStrategy.ID_CSS, LocatorStrategy.STRUCTURAL_CSS,
                      LocatorStrategy.NAME_ATTR}
_TIMEOUT_MS = 350


@dataclass
class ReplayResult:
    reported_success: bool = False
    llm_tokens: int = 0
    deopt_events: int = 0
    hot_patches_applied: int = 0
    transient_blockers_dismissed: int = 0
    notes: str = ""
    estimated_cost_usd: float = 0.0
    plan_invalidation: PlanInvalidation | None = None


class StaticPlaywrightRunner:
    def __init__(self, selector_cache: dict[int, str] | None = None) -> None:
        self.selector_cache = selector_cache if selector_cache is not None else {}

    @staticmethod
    def _selector(step: CompiledStep) -> str | None:
        if any(loc.strategy == LocatorStrategy.ITEM_SEMANTIC_MATCH
               for loc in step.polymorphic_locators):
            return ".product-card a.view-details-link"
        return next((loc.expr for loc in step.polymorphic_locators
                     if loc.strategy in _STATIC_STRATEGIES), None)

    async def _replay(self, page: Page, step: CompiledStep, selector: str | None,
                      value: str | None) -> None:
        action = step.action_type
        if action in {ActionType.WAIT, ActionType.SCROLL} or (
            action == ActionType.PRESS_KEY and selector == "body"
        ):
            await execute_action(page, AgentAction(action_type=action, value=value), None)
            return
        if selector is None:
            raise ValueError(f"No static CSS selector for {step.semantic_goal}")
        locator = page.locator(selector).first
        if action == ActionType.CLICK:
            await locator.click(timeout=_TIMEOUT_MS)
        elif action == ActionType.FILL:
            await locator.fill(value, timeout=_TIMEOUT_MS)
        elif action == ActionType.SELECT_OPTION:
            await locator.select_option(label=value, timeout=_TIMEOUT_MS)
        elif action == ActionType.PRESS_KEY:
            await locator.press(value, timeout=_TIMEOUT_MS)
        else:
            raise ValueError(f"Unsupported replay action {action.value}")
        await page.wait_for_load_state("domcontentloaded")

    async def _recover(
        self, page: Page, step: CompiledStep, value: str | None, params: dict[str, str],
        error: PlaywrightTimeoutError, result: ReplayResult, emit: Emit | None,
    ) -> bool:
        return False

    async def run(
        self, page: Page, plan: CompiledPlan, params: dict[str, str], emit: Emit | None = None,
    ) -> ReplayResult:
        params = validate_params(plan, params)
        result = ReplayResult()
        for step in plan.steps:
            if step.requires_human_approval or step.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT:
                result.notes = "Human approval required"
                return result
            selector = self.selector_cache.get(step.step_index, self._selector(step))
            value = render_value_template(step.value_template, params)
            try:
                await self._replay(page, step, selector, value)
            except PlaywrightTimeoutError as exc:
                result.notes = str(exc).splitlines()[0]
                if not await self._recover(page, step, value, params, exc, result, emit):
                    return result
                result.notes = ""
            except (PlaywrightError, ValueError) as exc:
                result.notes = str(exc)
                return result
            if emit is not None:
                await emit({
                    "event": "step", "phase_badge": "SELECTOR REPLAY", "step_index": step.step_index,
                    "action": step.semantic_goal, "locator_strategy": "static_css",
                    "llm_tokens": result.llm_tokens,
                })
        result.reported_success = True
        return result


class NaiveCacheRunner(StaticPlaywrightRunner):
    def __init__(
        self, observer: Observer, vlm_client: BaseVLMClient, *,
        selector_cache: dict[int, str] | None = None, settle_delay_s: float = 0.045,
    ) -> None:
        super().__init__(selector_cache)
        self.observer = observer
        self.vlm_client = vlm_client
        self.settle_delay_s = settle_delay_s

    async def _recover(
        self, page: Page, step: CompiledStep, value: str | None, params: dict[str, str],
        error: PlaywrightTimeoutError, result: ReplayResult, emit: Emit | None,
    ) -> bool:
        unguarded = step.model_copy(update={"pre_guards": [], "selection_guards": [], "post_guards": []})
        result.deopt_events += 1
        history: list[DeoptStepLog] = []
        trigger = None
        if emit is not None:
            await emit({"event": "deopt", "phase_badge": "DEOPT HEALING", "step_index": step.step_index,
                        "deopt_event": "selector_timeout", "llm_tokens": result.llm_tokens})
        for index in range(3):
            snapshot = await self.observer.observe(page, fast_mode=self.vlm_client.backend_name == "mock")
            if trigger is None:
                trigger = DeoptTrigger(
                    failed_step_index=step.step_index, semantic_goal=step.semantic_goal,
                    failed_phase=GuardPhase.PRE, reason=DeoptReason.ACTION_EXECUTION_ERROR,
                    current_url=snapshot.url, current_dom_hash=snapshot.dom_hash,
                    error_message=str(error),
                )
            try:
                response = await self.vlm_client.decide_deopt_action(
                    trigger, unguarded, value, params, snapshot, history, 3 - index,
                )
            except Exception as exc:
                result.notes = f"VLM recovery request failed: {exc}"
                return False
            result.llm_tokens += response.prompt_tokens + response.completion_tokens
            result.estimated_cost_usd += self.vlm_client.response_cost_usd(response)
            action = response.action
            fp = next((fp for fp in snapshot.interactive_elements
                       if fp.som_id == action.target_som_id), None)
            if classify_side_effect(action, fp) == SideEffectLevel.IRREVERSIBLE_COMMIT:
                return False
            dismiss = bool(
                fp and action.action_type == ActionType.CLICK
                and is_blocker_dismiss_element(fp, unguarded)
                and await is_safe_dismiss_target(page, fp)
            )
            if not dismiss and (action.action_type != step.action_type or action.value != value):
                return False
            try:
                await execute_action(
                    page, action, fp, strict_target=True,
                    timeout_ms=_TIMEOUT_MS, settle_delay_s=self.settle_delay_s,
                )
            except (PlaywrightError, ValueError) as exc:
                result.notes = str(exc).splitlines()[0]
                return False
            history.append(DeoptStepLog(
                substep_index=index, step_index=step.step_index,
                before_url=snapshot.url, after_url=page.url, action=action,
                success=True, target_css=fp.css_selector if fp else None,
                classified_as_blocker_dismiss=dismiss,
            ))
            if dismiss:
                result.transient_blockers_dismissed += 1
                # After clearing the obstruction, restore cached replay before asking the VLM again.
                try:
                    await self._replay(
                        page, step, self.selector_cache.get(step.step_index, self._selector(step)), value,
                    )
                except PlaywrightTimeoutError:
                    continue
                return True
            if fp and self.selector_cache.get(step.step_index) != fp.css_selector:
                self.selector_cache[step.step_index] = fp.css_selector
                result.hot_patches_applied += 1
            return True
        return False
