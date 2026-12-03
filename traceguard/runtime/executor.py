import asyncio
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from inspect import isawaitable
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

from traceguard.compiler.dep_graph import compute_rollback_window
from traceguard.compiler.guard_evaluator import (
    evaluate_branch_predicate,
    evaluate_post_guards,
    evaluate_pre_guards,
)
from traceguard.core.actions import classify_side_effect, execute_action
from traceguard.core.observer import Observer, compute_dom_delta
from traceguard.core.settler import wait_for_dom_quiescence
from traceguard.schemas.execution import (
    ApprovalRequest,
    DeoptReason,
    DeoptTrigger,
    ExecutionResult,
    ExecutionStatus,
    LocatorAttempt,
    StepExecutionRecord,
)
from traceguard.schemas.plan import (
    CompiledPlan,
    CompiledStep,
    ConditionalBranch,
    GuardPhase,
    GuardViolation,
)
from traceguard.schemas.telemetry import (
    ActionType,
    AgentAction,
    ElementFingerprint,
    PageSnapshot,
    SideEffectLevel,
)
from traceguard.storage.execution_store import ExecutionStore
from traceguard.storage.plan_store import PlanStore

from .hot_patcher import BLOCKER_LOCATOR_STRATEGIES, is_safe_dismiss_target
from .locator_resolver import PolymorphicLocatorResolver, locate_on_page, update_locator_cache
from .param_binder import render_value_template, validate_params

ApprovalCallback = Callable[[ApprovalRequest], bool | Awaitable[bool]]
NativeStepCallback = Callable[[StepExecutionRecord], Awaitable[None]]


def _matched_branch(
    step: CompiledStep, snapshot: PageSnapshot, phase: GuardPhase,
) -> ConditionalBranch | None:
    return next((branch for branch in step.branches if branch.trigger_phase == phase
                 and evaluate_branch_predicate(branch.predicate, snapshot)), None)


def _execution_result(
    plan: CompiledPlan, start_url: str, bound_params: dict[str, str],
) -> ExecutionResult:
    now = datetime.now(UTC).isoformat()
    return ExecutionResult(
        run_id=uuid4().hex, plan_id=plan.plan_id, task_family=plan.task_family,
        plan_version=plan.version, start_url=start_url, final_url=start_url,
        bound_params=bound_params, status=ExecutionStatus.SUCCESS, total_latency_ms=0.0,
        started_at_iso=now, finished_at_iso=now, steps_total=len(plan.steps),
    )


def _finish(result: ExecutionResult, timer: float) -> None:
    result.finished_at_iso = datetime.now(UTC).isoformat()
    result.total_latency_ms = (perf_counter() - timer) * 1000


def _deopt(
    plan: CompiledPlan, record: StepExecutionRecord, snapshot: PageSnapshot,
    phase: GuardPhase, reason: DeoptReason, violations: list[GuardViolation],
    error_message: str = "",
) -> DeoptTrigger:
    record.error_message = "; ".join(v.message for v in violations) or error_message
    if record.approval_required or record.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT:
        rollback = []
    elif reason == DeoptReason.ACTION_EXECUTION_ERROR:
        rollback = [record.step_index]
    else:
        rollback = compute_rollback_window(
            plan, record.step_index, phase, [v.guard_type for v in violations],
            relevant_item_available=False if phase == GuardPhase.SELECTION else None,
        )
    return DeoptTrigger(
        failed_step_index=record.step_index, failed_phase=phase, reason=reason,
        semantic_goal=record.semantic_goal, current_url=snapshot.url,
        current_dom_hash=snapshot.dom_hash, violations=violations,
        recommended_rollback_window=rollback, error_message=record.error_message,
    )


def _approval_request(
    plan: CompiledPlan, record: StepExecutionRecord, snapshot: PageSnapshot,
    params: dict[str, str], target: ElementFingerprint | None,
) -> ApprovalRequest:
    return ApprovalRequest(
        plan_id=plan.plan_id, task_family=plan.task_family, step_index=record.step_index,
        semantic_goal=record.semantic_goal, action_type=record.action_type, current_url=snapshot.url,
        side_effect_level=record.side_effect_level, target_text=target.text if target else "",
        bound_params=params, numeric_landmarks=snapshot.numeric_landmarks,
    )


class Tier2Executor:
    def __init__(
        self,
        observer: Observer,
        plan_store: PlanStore,
        execution_store: ExecutionStore | None = None,
        resolver: PolymorphicLocatorResolver | None = None,
        approval_callback: ApprovalCallback | None = None,
        *, settle_delay_s: float = 0.15, action_timeout_ms: int = 2_000,
    ) -> None:
        self.observer = observer
        self.plan_store = plan_store
        self.execution_store = execution_store
        self.resolver = resolver if resolver is not None else PolymorphicLocatorResolver()
        self.approval_callback = approval_callback
        self.settle_delay_s = settle_delay_s
        self.action_timeout_ms = action_timeout_ms

    async def run(
        self, plan: CompiledPlan, start_url: str, bound_params: dict[str, str],
        headless: bool = True, approval_callback: ApprovalCallback | None = None,
    ) -> ExecutionResult:
        params = validate_params(plan, bound_params)
        for step in plan.steps:
            render_value_template(step.value_template, params)
        timer = perf_counter()
        setup = _execution_result(plan, start_url, params)
        result = setup
        try:
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=headless)
                try:
                    page = await browser.new_page(viewport={"width": 1280, "height": 800})
                    await page.goto(start_url, wait_until="domcontentloaded", timeout=10_000)
                    result = await self.execute_on_page(
                        page, plan, params, approval_callback=approval_callback,
                    )
                finally:
                    await browser.close()
        except PlaywrightError as exc:
            if result is setup:
                result.status = ExecutionStatus.FAILED
            result.metadata["browser_error"] = str(exc)
        result.start_url = start_url
        result.started_at_iso = setup.started_at_iso
        _finish(result, timer)
        if self.execution_store is not None:
            self.execution_store.save_run(result)
        return result

    async def execute_on_page(
        self,
        page: Page,
        plan: CompiledPlan,
        bound_params: dict[str, str],
        start_step_index: int = 0,
        prior_steps: list[StepExecutionRecord] | None = None,
        approval_callback: ApprovalCallback | None = None,
        *,
        stop_step_index: int | None = None,
        step_callback: NativeStepCallback | None = None,
    ) -> ExecutionResult:
        stop = len(plan.steps) if stop_step_index is None else stop_step_index
        if not 0 <= start_step_index <= stop <= len(plan.steps):
            raise ValueError("Requested step range is outside the compiled plan")
        params = validate_params(plan, bound_params)
        values = {i: render_value_template(plan.steps[i].value_template, params)
                  for i in range(start_step_index, stop)}
        history = list(prior_steps or [])
        timer = perf_counter()
        result = _execution_result(plan, history[0].before_url if history else page.url, params)
        result.steps = history
        callback = approval_callback if approval_callback is not None else self.approval_callback
        cache_updates: dict[int, list[LocatorAttempt]] = {}
        blocker_hits: Counter[str] = Counter()
        branch_hits: Counter[str] = Counter()
        await wait_for_dom_quiescence(
            page, quiet_window_ms=min(120, round(self.settle_delay_s * 1000)),
        )

        index = start_step_index
        while index < stop:
            step = plan.steps[index]
            started = perf_counter()
            try:
                before = await self.observer.observe(page, fast_mode=True)
                if plan.transient_blockers and await self._try_dismiss_known_blockers(
                    page, plan, before=before, hits=blocker_hits,
                ):
                    before = await self.observer.observe(page, fast_mode=True)
            except PlaywrightError as exc:
                result.status = ExecutionStatus.FAILED
                result.metadata["observation_error"] = str(exc)
                break
            branch = _matched_branch(step, before, GuardPhase.PRE)
            outcome = None
            if branch is None:
                record = self._step_record(step, before)
                outcome = await self._execute_step(
                    page, plan, step, record, before, params, values[index], callback,
                )
                if update_locator_cache(step, record.locator_attempts):
                    cache_updates[step.step_index] = record.locator_attempts
                record.step_latency_ms = (perf_counter() - started) * 1000
                result.steps.append(record)
                if step_callback is not None:
                    await step_callback(record)
                if (outcome is None or (isinstance(outcome, DeoptTrigger)
                        and outcome.reason == DeoptReason.POST_GUARD_VIOLATION)) and any(
                    edge.trigger_phase == GuardPhase.POST for edge in step.branches
                ):
                    try:
                        before = await self.observer.observe(page, fast_mode=True)
                    except PlaywrightError as exc:
                        result.status = ExecutionStatus.FAILED
                        result.metadata["observation_error"] = str(exc)
                        break
                    branch = _matched_branch(step, before, GuardPhase.POST)
            if branch is not None:
                if not index < branch.resume_at_step_index <= stop:
                    record = self._step_record(step, before)
                    result.steps.append(record)
                    outcome = _deopt(
                        plan, record, before, branch.trigger_phase,
                        DeoptReason.PRE_GUARD_VIOLATION, [],
                        "Conditional branch resume index is outside the execution range",
                    ).model_copy(update={"branch_id": branch.branch_id})
                else:
                    outcome = await self._execute_branch(
                        page, plan, step, branch, before, result, callback, step_callback,
                    )
                    if outcome is None:
                        branch.hit_count += 1
                        branch_hits[branch.branch_id] += 1
                        index = branch.resume_at_step_index
                        continue
            if isinstance(outcome, DeoptTrigger):
                result.status = ExecutionStatus.DEOPT_REQUIRED
                result.deopt_trigger = outcome
                break
            if isinstance(outcome, ApprovalRequest):
                result.status = ExecutionStatus.APPROVAL_REQUIRED
                result.pending_approval = outcome
                break
            index += 1

        result.final_url = page.url
        result.steps_executed = len({record.step_index for record in result.steps if record.success})
        result.locator_cache_updated = bool(cache_updates)
        result.metadata["transient_blockers_dismissed"] = blocker_hits.total()
        result.metadata["branches_taken"] = branch_hits.total()
        if branch_hits:
            result.metadata["branch_hits"] = dict(branch_hits)

        def merge_hits(stored: CompiledPlan) -> None:
            for rule in stored.transient_blockers:
                rule.hit_count += blocker_hits[rule.rule_id]
            for step in stored.steps:
                for branch in step.branches:
                    branch.hit_count += branch_hits[branch.branch_id]

        if cache_updates or blocker_hits or branch_hits:
            # The page API can also execute an in-memory plan that has never been saved.
            with suppress(KeyError):
                self.plan_store.update_plan_in_place(
                    plan, locator_attempts=cache_updates,
                    mutate=merge_hits if blocker_hits or branch_hits else None,
                )
        _finish(result, timer)
        return result

    @staticmethod
    def _step_record(step: CompiledStep, before: PageSnapshot) -> StepExecutionRecord:
        return StepExecutionRecord(
            step_index=step.step_index, semantic_goal=step.semantic_goal,
            action_type=step.action_type, side_effect_level=step.side_effect_level,
            before_url=before.url, before_dom_hash=before.dom_hash,
        )

    async def _execute_branch(
        self, page: Page, plan: CompiledPlan, anchor: CompiledStep, branch: ConditionalBranch,
        before: PageSnapshot, result: ExecutionResult, callback: ApprovalCallback | None,
        step_callback: NativeStepCallback | None,
    ) -> DeoptTrigger | ApprovalRequest | None:
        for position, branch_step in enumerate(branch.branch_steps):
            step = CompiledStep(step_index=anchor.step_index, **branch_step.model_dump())
            record = self._step_record(step, before)
            started = perf_counter()
            try:
                value = render_value_template(step.value_template, result.bound_params)
                outcome = await self._execute_step(
                    page, plan, step, record, before, result.bound_params, value, callback,
                )
                if outcome is None and position + 1 < len(branch.branch_steps):
                    before = await self.observer.observe(page, fast_mode=True)
            except (ValueError, PlaywrightError) as exc:
                record.success = False
                outcome = _deopt(
                    plan, record, before, branch.trigger_phase, DeoptReason.ACTION_EXECUTION_ERROR,
                    [], str(exc),
                )
            record.step_latency_ms = (perf_counter() - started) * 1000
            result.steps.append(record)
            if step_callback is not None:
                await step_callback(record)
            if isinstance(outcome, DeoptTrigger):
                return outcome.model_copy(update={
                    "branch_id": branch.branch_id, "recommended_rollback_window": [],
                })
            if outcome is not None:
                return outcome
        return None

    async def _try_dismiss_known_blockers(
        self, page: Page, plan: CompiledPlan, *, before: PageSnapshot | None = None,
        hits: Counter[str] | None = None,
    ) -> int:
        dismissals = 0
        for rule in plan.transient_blockers:
            try:
                path = urlsplit(page.url).path or "/"
                if (rule.dismiss_locator_strategy not in BLOCKER_LOCATOR_STRATEGIES
                        or not re.fullmatch(rule.url_path_regex, path)):
                    continue
                locator = locate_on_page(
                    page, rule.dismiss_locator_strategy, rule.dismiss_locator_expr,
                ).first
                async with asyncio.timeout(0.15):
                    if not await locator.is_visible():
                        continue
                snapshot = before or await self.observer.observe(page, fast_mode=True)
                fp = await self.resolver.live_fingerprint(locator, snapshot)
                if fp is None or (rule.dismiss_text_hint and rule.dismiss_text_hint.casefold()
                                  != (fp.aria_label or fp.text).strip().casefold()):
                    continue
                if not await is_safe_dismiss_target(page, fp):
                    continue
                await execute_action(
                    page, AgentAction(action_type=ActionType.CLICK, target_som_id=fp.som_id),
                    fp, strict_target=True, timeout_ms=400, settle_delay_s=self.settle_delay_s,
                )
                if await locator.is_visible():
                    continue
            except (PlaywrightError, TimeoutError, ValueError, re.error):
                continue
            before = None
            rule.hit_count += 1
            dismissals += 1
            if hits is not None:
                hits[rule.rule_id] += 1
        return dismissals

    async def _execute_step(
        self, page: Page, plan: CompiledPlan, step: CompiledStep, record: StepExecutionRecord,
        before: PageSnapshot, params: dict[str, str], value: str | None,
        callback: ApprovalCallback | None,
    ) -> DeoptTrigger | ApprovalRequest | None:
        pre = evaluate_pre_guards(step.pre_guards, before, params)
        record.pre_guard_result = pre
        if not pre.passed:
            return _deopt(
                plan, record, before, GuardPhase.PRE, DeoptReason.PRE_GUARD_VIOLATION, pre.violations,
            )

        resolution = await self.resolver.resolve(page, step, before, params)
        record.locator_attempts = resolution.attempts
        record.selection_guard_result = resolution.selection_guard_result
        record.selected_item = resolution.selected_item
        if resolution.matched_locator is not None:
            record.matched_locator_strategy = resolution.matched_locator.strategy
            record.matched_locator_expr = resolution.matched_locator.expr
        if not resolution.matched:
            reason = resolution.failure_reason or DeoptReason.LOCATOR_NOT_FOUND
            phase = (
                GuardPhase.SELECTION if reason == DeoptReason.SELECTION_GUARD_VIOLATION
                else GuardPhase.PRE
            )
            return _deopt(
                plan, record, before, phase, reason,
                resolution.selection_guard_result.violations if resolution.selection_guard_result else [],
                resolution.error_message,
            )

        target = resolution.fingerprint
        if (step.action_type == ActionType.PRESS_KEY and record.matched_locator_expr == "body"
                and target is not None and target.tag == "body"):
            target = None  # Phase 2 uses the body locator for a global key press.
        action = AgentAction(
            action_type=step.action_type, target_som_id=target.som_id if target else None,
            value=value, reasoning=step.semantic_goal,
        )
        if (step.requires_human_approval
                or classify_side_effect(action, target) == SideEffectLevel.IRREVERSIBLE_COMMIT):
            record.side_effect_level = SideEffectLevel.IRREVERSIBLE_COMMIT
        if record.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT:
            request = await self._require_approval(
                page, plan, step, record, before, params, resolution.fingerprint, callback,
            )
            if request is not None:
                return request

        record.rendered_value = value
        try:
            if (target is not None and action.action_type == ActionType.CLICK
                    and record.side_effect_level != SideEffectLevel.READ_ONLY):
                # Distinguish an obstructed target from an action that may have reached the app.
                await page.locator(target.css_selector).first.click(
                    trial=True, timeout=self.action_timeout_ms,
                )
            record.action_attempted = True
            await execute_action(
                page, action, target, strict_target=True, timeout_ms=self.action_timeout_ms,
                settle_delay_s=self.settle_delay_s,
            )
            after = await self.observer.observe(page, fast_mode=True)
        except Exception as exc:
            current = before.model_copy(update={"url": page.url})
            with suppress(PlaywrightError):
                current = await self.observer.observe(page, fast_mode=True)
            record.after_url = current.url
            record.dom_delta = compute_dom_delta(before, current)
            return _deopt(
                plan, record, current, GuardPhase.POST, DeoptReason.ACTION_EXECUTION_ERROR, [],
                str(exc) or type(exc).__name__,
            )

        record.after_url = after.url
        record.dom_delta = compute_dom_delta(before, after)
        post = evaluate_post_guards(step.post_guards, after, record.dom_delta, params)
        record.post_guard_result = post
        if not post.passed:
            return _deopt(
                plan, record, after, GuardPhase.POST, DeoptReason.POST_GUARD_VIOLATION,
                post.violations,
            )
        record.success = True
        return None

    async def _require_approval(
        self, page: Page, plan: CompiledPlan, step: CompiledStep, record: StepExecutionRecord,
        before: PageSnapshot, params: dict[str, str], target: ElementFingerprint | None,
        callback: ApprovalCallback | None,
    ) -> ApprovalRequest | None:
        request = _approval_request(plan, record, before, params, target)
        record.approval_required = True
        record.approval_granted = False
        if callback is None:
            return request
        try:
            decision = callback(request.model_copy(deep=True))
            granted = await decision if isawaitable(decision) else decision
        except Exception as exc:
            record.error_message = f"Approval callback failed: {exc}"
            return request
        if not granted:
            return request

        # The page may change while the approver considers the request.
        try:
            latest = await self.observer.observe(page, fast_mode=True)
            live = await self.resolver.resolve(page, step, latest, params)
        except PlaywrightError as exc:
            record.error_message = f"Could not verify the approved target: {exc}"
            return request
        record.locator_attempts = [*record.locator_attempts, *live.attempts]
        if (not live.matched or live.fingerprint != target or latest.url != before.url
                or latest.dom_hash != before.dom_hash
                or latest.structured_items != before.structured_items):
            record.error_message = "The page changed while approval was pending"
            return _approval_request(plan, record, latest, params, live.fingerprint)
        record.approval_granted = True
        return None
