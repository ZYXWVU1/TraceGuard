from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from inspect import isawaitable
from time import perf_counter
from uuid import uuid4

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

from traceguard.core.actions import classify_side_effect
from traceguard.core.interpreter import Tier0Interpreter
from traceguard.core.observer import Observer
from traceguard.schemas.deopt import (
    DeoptEvent,
    DeoptStepLog,
    ExecutionPathMode,
    HealingOutcome,
    TieredRunResult,
)
from traceguard.schemas.execution import (
    ApprovalRequest,
    DeoptTrigger,
    ExecutionResult,
    ExecutionStatus,
)
from traceguard.schemas.plan import CompiledPlan
from traceguard.schemas.telemetry import (
    AgentAction,
    ElementFingerprint,
    PageSnapshot,
    SideEffectLevel,
    TraceStatus,
)
from traceguard.storage.execution_store import ExecutionStore
from traceguard.storage.plan_store import PlanStore
from traceguard.storage.trace_store import TraceStore
from traceguard.vlm.base import BaseVLMClient

from .deopt_runtime import DeoptRuntime, is_replay_barrier
from .exceptions import PlanNotFoundError
from .executor import ApprovalCallback, NativeStepCallback, Tier2Executor
from .locator_resolver import PolymorphicLocatorResolver
from .param_binder import render_value_template, validate_params
from .router import LocalIntentRouter

DeoptCallback = Callable[[DeoptTrigger | DeoptStepLog | DeoptEvent], Awaitable[None]]


@dataclass(frozen=True)
class PlanInvalidationPolicy:
    max_deopts_per_run: int = 2
    max_deopt_step_ratio: float = 0.40
    invalidate_on_healing_failure: bool = True

    def __post_init__(self) -> None:
        if self.max_deopts_per_run < 0 or not 0 <= self.max_deopt_step_ratio <= 1:
            raise ValueError("Invalid deoptimization limits")

    def should_invalidate(self, plan: CompiledPlan, deopt_events: list[DeoptEvent]) -> bool:
        count = len(deopt_events)
        return (
            count > self.max_deopts_per_run
            or (count >= 2 and count / max(len(plan.steps), 1) > self.max_deopt_step_ratio)
            or (self.invalidate_on_healing_failure and any(
                event.outcome == HealingOutcome.HEALING_FAILED for event in deopt_events
            ))
        )


def _new_result(start_url: str, params: dict[str, str], plan: CompiledPlan | None = None) -> TieredRunResult:
    now = datetime.now(UTC).isoformat()
    return TieredRunResult(
        run_id=uuid4().hex, start_url=start_url, final_url=start_url, bound_params=params,
        plan_id=plan.plan_id if plan else None, plan_version=plan.version if plan else None,
        task_family=plan.task_family if plan else None, status=ExecutionStatus.FAILED,
        execution_mode=ExecutionPathMode.FAILED, started_at_iso=now, finished_at_iso=now,
    )


def _finish(result: TieredRunResult, started: float) -> None:
    result.total_llm_tokens = result.total_prompt_tokens + result.total_completion_tokens
    result.total_latency_ms = (perf_counter() - started) * 1000
    result.finished_at_iso = datetime.now(UTC).isoformat()


class TraceGuardRuntime:
    def __init__(
        self, observer: Observer, vlm_client: BaseVLMClient, trace_store: TraceStore,
        plan_store: PlanStore, execution_store: ExecutionStore | None = None,
        invalidation_policy: PlanInvalidationPolicy | None = None, max_vlm_steps_per_deopt: int = 4,
        fallback_to_tier0_on_miss: bool = False, fallback_to_tier0_on_invalidation: bool = False,
        *, settle_delay_s: float = 0.15, fast_vlm_observation: bool = False,
        resolver: PolymorphicLocatorResolver | None = None, action_timeout_ms: int = 2_000,
    ) -> None:
        self.observer = observer
        self.vlm_client = vlm_client
        self.trace_store = trace_store
        self.plan_store = plan_store
        self.execution_store = execution_store
        self.invalidation_policy = invalidation_policy or PlanInvalidationPolicy()
        self.fallback_to_tier0_on_miss = fallback_to_tier0_on_miss
        self.fallback_to_tier0_on_invalidation = fallback_to_tier0_on_invalidation
        self.router = LocalIntentRouter(plan_store)
        self.resolver = resolver or PolymorphicLocatorResolver()
        self.tier2 = Tier2Executor(
            observer, plan_store, resolver=self.resolver, settle_delay_s=settle_delay_s,
            action_timeout_ms=action_timeout_ms,
        )
        self.deopt_runtime = DeoptRuntime(
            observer, vlm_client, plan_store, self.resolver, max_vlm_steps_per_deopt,
            settle_delay_s=settle_delay_s, fast_vlm_observation=fast_vlm_observation,
            action_timeout_ms=action_timeout_ms,
        )

    async def run(
        self, start_url: str, instruction: str | None = None, task_family: str | None = None,
        plan_id: str | None = None, params: dict[str, str] | None = None, headless: bool = True,
        approval_callback: ApprovalCallback | None = None,
    ) -> TieredRunResult:
        started = perf_counter()
        bindings = dict(params or {})
        result = _new_result(start_url, bindings)
        try:
            if plan_id or task_family:
                plan, route = self.router.route_explicit(task_family or "", bindings, plan_id)
            else:
                routed = self.router.route_instruction(instruction or "", bindings)
                if routed is None:
                    raise PlanNotFoundError("No active compiled plan matched the instruction")
                plan, route = routed
        except PlanNotFoundError:
            if not instruction or not (self.fallback_to_tier0_on_miss
                                        or self._requested_plan_invalidated(task_family, plan_id)):
                raise
            result.task_family = task_family
            await self._fallback(result, instruction, headless, approval_callback)
            _finish(result, started)
            return result

        bindings = route.extracted_params
        for step in plan.steps:
            render_value_template(step.value_template, bindings)
        setup = _new_result(start_url, bindings, plan)
        result = setup
        try:
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=headless)
                try:
                    page = await browser.new_page(viewport={"width": 1280, "height": 800})
                    await page.goto(start_url, wait_until="domcontentloaded", timeout=10_000)
                    result = await self.execute_on_page(
                        page, plan, start_url, bindings, approval_callback, persist=False,
                    )
                finally:
                    await browser.close()
        except PlaywrightError as exc:
            result.error_message = str(exc)

        if (instruction and result.plan_invalidated and self.fallback_to_tier0_on_invalidation
                and self._can_restart(result)):
            await self._fallback(result, instruction, headless, approval_callback)
        result.started_at_iso = setup.started_at_iso
        _finish(result, started)
        self._save(result, plan)
        return result

    async def execute_on_page(
        self, page: Page, plan: CompiledPlan, start_url: str, bound_params: dict[str, str],
        approval_callback: ApprovalCallback | None = None, *, persist: bool = True,
        step_callback: NativeStepCallback | None = None, deopt_callback: DeoptCallback | None = None,
    ) -> TieredRunResult:
        started = perf_counter()
        if plan.is_invalidated:
            raise PlanNotFoundError(f"Plan is invalidated: {plan.plan_id}")
        params = validate_params(plan, bound_params)
        result = _new_result(start_url, params, plan)
        await self._execute(page, plan, result, approval_callback, step_callback, deopt_callback)
        result.final_url = page.url
        _finish(result, started)
        if persist:
            self._save(result, plan)
        return result

    async def _execute(
        self, page: Page, plan: CompiledPlan, result: TieredRunResult,
        approval_callback: ApprovalCallback | None,
        step_callback: NativeStepCallback | None, deopt_callback: DeoptCallback | None,
    ) -> None:
        current = 0
        while current < len(plan.steps):
            native = await self.tier2.execute_on_page(
                page, plan, result.bound_params, start_step_index=current,
                approval_callback=approval_callback, step_callback=step_callback,
            )
            result.steps.extend(native.steps)
            result.tier2_steps_executed += native.steps_executed
            result.tier2_latency_ms += native.total_latency_ms
            result.branches_taken += native.metadata.get("branches_taken", 0)
            result.transient_blockers_auto_dismissed += native.metadata.get(
                "transient_blockers_dismissed", 0,
            )
            if native.status == ExecutionStatus.SUCCESS:
                break
            if native.pending_approval:
                self._halt_for_approval(result, native.pending_approval)
                return
            if native.deopt_trigger is None:
                result.error_message = native.metadata.get("observation_error", "Native replay failed")
                return
            result.terminal_deopt_trigger = native.deopt_trigger
            if len(result.deopt_events) >= self.invalidation_policy.max_deopts_per_run:
                self._invalidate(plan, result, "Deoptimization budget exhausted")
                return
            if deopt_callback is not None:
                await deopt_callback(native.deopt_trigger)
            event = await self.deopt_runtime.heal(
                page, plan, native.deopt_trigger, result.bound_params, result.start_url,
                event_index=len(result.deopt_events), approval_callback=approval_callback,
                failed_record=native.steps[-1], prior_steps=result.steps[:-1],
                prior_events=result.deopt_events,
                action_callback=deopt_callback,
            )
            result.deopt_events.append(event)
            if deopt_callback is not None:
                await deopt_callback(event)
            result.deopt_latency_ms += event.deopt_latency_ms
            result.total_prompt_tokens += event.deopt_prompt_tokens
            result.total_completion_tokens += event.deopt_completion_tokens
            result.estimated_cost_usd += sum(log.estimated_cost_usd for log in event.vlm_steps)
            if event.hot_patch and event.hot_patch.patch_type != "none":
                result.hot_patches_applied += 1
            if event.pending_approval:
                self._halt_for_approval(result, event.pending_approval)
                return
            if self.invalidation_policy.should_invalidate(plan, result.deopt_events):
                self._invalidate(plan, result, event.error_message or "Deoptimization ratio exceeded")
                return
            if event.resumed_at_step_index is None:
                result.error_message = event.error_message or "Localized recovery failed"
                return
            current = event.resumed_at_step_index
            result.terminal_deopt_trigger = None

        result.status = ExecutionStatus.SUCCESS
        result.execution_mode = (ExecutionPathMode.TIER2_WITH_OSR_HEALING if result.deopt_events
                                 else ExecutionPathMode.TIER2_PURE)

    @staticmethod
    def _halt_for_approval(result: TieredRunResult, request: ApprovalRequest) -> None:
        result.status = ExecutionStatus.APPROVAL_REQUIRED
        result.execution_mode = ExecutionPathMode.HALTED_APPROVAL
        result.pending_approval = request

    def _invalidate(self, plan: CompiledPlan, result: TieredRunResult, message: str) -> None:
        def invalidate(stored: CompiledPlan) -> None:
            stored.is_invalidated = True

        invalidate(plan)
        with suppress(KeyError):
            self.plan_store.update_plan_in_place(plan, mutate=invalidate)
        result.plan_invalidated = True
        result.error_message = message

    def _requested_plan_invalidated(self, task_family: str | None, plan_id: str | None) -> bool:
        if not self.fallback_to_tier0_on_invalidation:
            return False
        if plan_id:
            try:
                return self.plan_store.load_plan(plan_id).is_invalidated
            except KeyError:
                return False
        plan = self.plan_store.load_latest_plan(task_family, include_invalidated=True) if task_family else None
        return plan is not None and plan.is_invalidated

    @staticmethod
    def _can_restart(result: TieredRunResult) -> bool:
        # Tier 0 starts from the beginning. A prior mutation may have reached the application.
        native = [*result.steps, *(step for event in result.deopt_events for step in event.native_steps)]
        return not any(
            step.action_attempted and is_replay_barrier(step.action_type, step.side_effect_level)
            for step in native
        ) and not any(
            step.action_attempted
            and is_replay_barrier(step.action.action_type, step.side_effect_level)
            for event in result.deopt_events for step in event.vlm_steps
        )

    async def _fallback(
        self, result: TieredRunResult, instruction: str, headless: bool,
        callback: ApprovalCallback | None,
    ) -> None:
        async def gate(
            page: Page, before: PageSnapshot, action: AgentAction, fp: ElementFingerprint | None,
            index: int,
        ) -> bool:
            effect = classify_side_effect(action, fp)
            if effect != SideEffectLevel.IRREVERSIBLE_COMMIT:
                return True
            request = ApprovalRequest(
                plan_id=result.plan_id or result.run_id, task_family=result.task_family or "",
                step_index=index, semantic_goal=instruction, action_type=action.action_type,
                current_url=before.url, side_effect_level=effect, target_text=fp.text if fp else "",
                bound_params=result.bound_params, numeric_landmarks=before.numeric_landmarks,
            )
            result.pending_approval = request
            if callback is None:
                return False
            decision = callback(request.model_copy(deep=True))
            if not (await decision if isawaitable(decision) else decision):
                return False
            latest = await self.observer.observe(page, fast_mode=True)
            if latest.url != before.url or latest.dom_hash != before.dom_hash or fp not in latest.interactive_elements:
                return False
            result.pending_approval = None
            return True

        interpreter = Tier0Interpreter(self.observer, self.vlm_client, self.trace_store, action_gate=gate)
        trace = await interpreter.run(
            instruction, result.start_url, result.task_family, result.bound_params, headless,
        )
        if trace.steps:
            result.final_url = trace.steps[-1].after_url
        result.fallback_trace_id = trace.trace_id
        result.total_prompt_tokens += trace.total_prompt_tokens
        result.total_completion_tokens += trace.total_completion_tokens
        result.estimated_cost_usd += sum(step.estimated_cost_usd for step in trace.steps)
        result.error_message = trace.final_answer if trace.status != TraceStatus.SUCCESS else None
        if result.pending_approval:
            self._halt_for_approval(result, result.pending_approval)
        else:
            result.execution_mode = ExecutionPathMode.TIER0_FALLBACK
            result.status = (ExecutionStatus.SUCCESS if trace.status == TraceStatus.SUCCESS
                             else ExecutionStatus.FAILED)

    def _save(self, result: TieredRunResult, plan: CompiledPlan) -> None:
        if self.execution_store is None:
            return
        completed = {step.step_index for step in result.steps if step.success}
        completed.update(
            event.trigger.failed_step_index for event in result.deopt_events
            if event.resumed_at_step_index is not None
        )
        self.execution_store.save_run(ExecutionResult(
            run_id=result.run_id, plan_id=plan.plan_id, task_family=plan.task_family,
            plan_version=plan.version, status=result.status, start_url=result.start_url,
            final_url=result.final_url, bound_params=result.bound_params,
            llm_tokens_used=result.total_llm_tokens, total_latency_ms=result.total_latency_ms,
            started_at_iso=result.started_at_iso, finished_at_iso=result.finished_at_iso,
            steps_executed=len(completed), steps_total=len(plan.steps), steps=result.steps,
            deopt_trigger=result.terminal_deopt_trigger if result.status == ExecutionStatus.FAILED else None,
            pending_approval=result.pending_approval,
            locator_cache_updated=any(step.locator_attempts for step in result.steps),
            metadata={"tiered_run": result.model_dump(mode="json")},
        ))
