import asyncio
import re
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from inspect import isawaitable
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode, urljoin, urlsplit
from uuid import uuid4

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from traceguard.compiler.guard_evaluator import (
    evaluate_post_guards,
    evaluate_pre_guards,
    evaluate_selection_guards,
)
from traceguard.core.actions import classify_side_effect, execute_action
from traceguard.core.observer import Observer, compute_dom_delta
from traceguard.schemas.deopt import DeoptEvent, DeoptStepLog, HealingOutcome, HotPatchRecord
from traceguard.schemas.execution import (
    ApprovalRequest,
    DeoptReason,
    DeoptTrigger,
    ExecutionStatus,
    StepExecutionRecord,
)
from traceguard.schemas.plan import (
    BranchActionStep,
    BranchPredicate,
    BranchPredicateType,
    CompiledPlan,
    CompiledStep,
    GuardCondition,
    GuardPhase,
    GuardType,
    PolymorphicLocator,
)
from traceguard.schemas.telemetry import (
    ActionType,
    ElementFingerprint,
    PageSnapshot,
    SideEffectLevel,
)
from traceguard.storage.plan_store import PlanStore
from traceguard.vlm.base import BaseVLMClient

from .branching import (
    detect_conditional_state_predicate,
    is_add_control,
    is_branch_navigation,
    stock_selection_guards,
    synthesize_branch_step,
)
from .executor import ApprovalCallback, Tier2Executor
from .hot_patcher import (
    apply_conditional_branch_patch,
    apply_permanent_locator_patch,
    apply_transient_blocker_patch,
    is_blocker_dismiss_element,
    is_safe_dismiss_target,
    synthesize_hot_patch_locators,
    verify_hot_patch_locators,
)
from .locator_resolver import PolymorphicLocatorResolver, _item_for
from .param_binder import render_value_template, validate_params

RecoveryActionCallback = Callable[[DeoptStepLog], Awaitable[None]]


def is_replay_barrier(action_type: ActionType, effect: SideEffectLevel) -> bool:
    return effect == SideEffectLevel.IRREVERSIBLE_COMMIT or (
        effect == SideEffectLevel.REVERSIBLE_WRITE
        and action_type in {ActionType.CLICK, ActionType.PRESS_KEY, ActionType.SELECT_OPTION}
    )


def safe_rollback_window(
    plan: CompiledPlan, trigger: DeoptTrigger, prior_steps: list[StepExecutionRecord] | None = None,
    prior_events: list[DeoptEvent] | None = None,
) -> list[int]:
    failed = trigger.failed_step_index
    barriers = [
        step.step_index for step in plan.steps
        if step.step_index < failed and (
            step.requires_human_approval or is_replay_barrier(step.action_type, step.side_effect_level)
        )
    ]
    events = prior_events or []
    native_steps = [*(prior_steps or []), *(step for event in events for step in event.native_steps)]
    barriers.extend(
        record.step_index for record in native_steps
        if record.step_index < failed and record.action_attempted
        and is_replay_barrier(record.action_type, record.side_effect_level)
    )
    barriers.extend(
        log.step_index for event in events for log in event.vlm_steps
        if log.step_index is not None and log.step_index < failed and log.action_attempted
        and is_replay_barrier(log.action.action_type, log.side_effect_level)
    )
    barrier = max(barriers, default=-1)
    earliest = min(
        (index for index in trigger.recommended_rollback_window if barrier < index < failed),
        default=failed,
    )
    return list(range(earliest, failed + 1))


def _retry_safe(
    step: CompiledStep, trigger: DeoptTrigger, record: StepExecutionRecord | None,
    effect: SideEffectLevel,
) -> bool:
    if trigger.reason not in {DeoptReason.ACTION_EXECUTION_ERROR, DeoptReason.POST_GUARD_VIOLATION}:
        return True  # The failure occurred before native dispatch.
    if (trigger.reason == DeoptReason.ACTION_EXECUTION_ERROR and record is not None
            and not record.action_attempted):
        return True
    if (step.requires_human_approval or effect == SideEffectLevel.IRREVERSIBLE_COMMIT
            or (record is not None and record.approval_granted)):
        return False
    if effect == SideEffectLevel.READ_ONLY:
        return True
    if trigger.reason != DeoptReason.POST_GUARD_VIOLATION:
        return False
    # Require evidence the write never landed before retrying a non-read-only action.
    writes = [
        guard for guard in step.post_guards
        if guard.guard_type == GuardType.NUMERIC_LANDMARK_DELTA and guard.params["expected_delta"]
    ]
    actuals = {violation.guard_id: violation.actual for violation in trigger.violations}
    return bool(writes) and all(actuals.get(guard.guard_id) == 0.0 for guard in writes)


def _rollback_url(
    plan: CompiledPlan, start_url: str, index: int, history: list[StepExecutionRecord],
) -> str | None:
    if index == 0:
        return start_url
    observed = next((record.before_url for record in reversed(history)
                     if record.step_index == index), None)
    if observed:
        candidate = urljoin(start_url, observed)
        start, target = urlsplit(start_url), urlsplit(candidate)
        if (start.scheme, start.netloc) == (target.scheme, target.netloc):
            return candidate
    for guard in plan.steps[index].pre_guards:
        if guard.guard_type != GuardType.URL_PATTERN:
            continue
        pattern = guard.params["path_regex"].removeprefix("^").removesuffix("$")
        literal = re.sub(r"\\(.)", r"\1", pattern)
        if re.escape(literal) == pattern and literal.startswith("/") and not literal.startswith("//"):
            query = urlencode(guard.params.get("required_query_params", {}), doseq=True)
            return urljoin(start_url, literal + (f"?{query}" if query else ""))
    return None


@dataclass
class _Recovery:
    page: Page
    plan: CompiledPlan
    params: dict[str, str]
    event: DeoptEvent
    approval_callback: ApprovalCallback | None
    artifacts_id: str
    action_callback: RecoveryActionCallback | None


class DeoptRuntime:
    def __init__(
        self, observer: Observer, vlm_client: BaseVLMClient, plan_store: PlanStore,
        resolver: PolymorphicLocatorResolver, max_vlm_steps: int = 4, *,
        settle_delay_s: float = 0.15, fast_vlm_observation: bool = False,
        action_timeout_ms: int = 2_000,
    ) -> None:
        if max_vlm_steps < 0:
            raise ValueError("The VLM step budget must be non-negative")
        self.observer = observer
        self.vlm_client = vlm_client
        self.plan_store = plan_store
        self.resolver = resolver
        self.max_vlm_steps = max_vlm_steps
        self.settle_delay_s = settle_delay_s
        self.fast_vlm_observation = fast_vlm_observation
        self.action_timeout_ms = action_timeout_ms
        self.tier2 = Tier2Executor(
            observer, plan_store, resolver=resolver, settle_delay_s=settle_delay_s,
            action_timeout_ms=action_timeout_ms,
        )

    async def heal(
        self, page: Page, plan: CompiledPlan, trigger: DeoptTrigger,
        bound_params: dict[str, str], start_url: str, event_index: int = 0,
        approval_callback: ApprovalCallback | None = None, *,
        failed_record: StepExecutionRecord | None = None,
        prior_steps: list[StepExecutionRecord] | None = None,
        prior_events: list[DeoptEvent] | None = None,
        action_callback: RecoveryActionCallback | None = None,
    ) -> DeoptEvent:
        started = perf_counter()
        event = DeoptEvent(event_index=event_index, trigger=trigger, outcome=HealingOutcome.HEALING_FAILED)
        context = _Recovery(
            page, plan, validate_params(plan, bound_params), event, approval_callback,
            f"deopt-{uuid4().hex}", action_callback,
        )
        def increment_count(stored: CompiledPlan) -> None:
            stored.deopt_count += 1

        increment_count(plan)
        with suppress(KeyError):
            self.plan_store.update_plan_in_place(plan, mutate=increment_count)
        try:
            await self._recover(context, start_url, failed_record, prior_steps or [], prior_events or [])
        except (PlaywrightError, OSError) as exc:
            event.outcome = HealingOutcome.HEALING_FAILED
            event.error_message = str(exc)
        event.deopt_prompt_tokens = sum(log.prompt_tokens for log in event.vlm_steps)
        event.deopt_completion_tokens = sum(log.completion_tokens for log in event.vlm_steps)
        event.deopt_latency_ms = (perf_counter() - started) * 1000
        return event

    async def _recover(
        self, context: _Recovery, start_url: str, failed_record: StepExecutionRecord | None,
        history: list[StepExecutionRecord], prior_events: list[DeoptEvent],
    ) -> None:
        event, plan = context.event, context.plan
        trigger = event.trigger
        index = trigger.failed_step_index
        step = plan.steps[index]
        if trigger.branch_id is not None:
            # Partial branch execution cannot be retried as the original mainline action.
            event.error_message = trigger.error_message or "Conditional branch execution failed"
            return
        effect = failed_record.side_effect_level if failed_record else step.side_effect_level
        if not _retry_safe(step, trigger, failed_record, effect):
            event.error_message = "The action may already have changed application state"
            return
        before = await self.observer.observe(context.page, fast_mode=True)
        predicate = detect_conditional_state_predicate(before, step)
        if predicate is not None:
            await self._repair_conditional(context, step, predicate, effect)
            return
        window = safe_rollback_window(plan, trigger, history, prior_events)
        if window[0] == index:
            await self._repair_step(context, step, trigger, failed_record, context.approval_callback)
            return

        target_url = _rollback_url(plan, start_url, window[0], history)
        if target_url is None:
            event.error_message = "The rollback entry URL could not be established"
            return
        await context.page.goto(target_url, wait_until="domcontentloaded", timeout=10_000)
        for position in window:
            event.rollback_window_used.append(position)
            # A prior step discovered to be irreversible at runtime must also halt the replay.
            callback = context.approval_callback if position == index else None
            native = await self.tier2.execute_on_page(
                context.page, plan, context.params, start_step_index=position,
                stop_step_index=position + 1, approval_callback=callback,
            )
            event.native_steps.extend(native.steps)
            if native.status == ExecutionStatus.SUCCESS:
                continue
            if native.pending_approval:
                event.pending_approval = native.pending_approval
                event.outcome = HealingOutcome.APPROVAL_REQUIRED
                return
            if native.deopt_trigger is None:
                event.outcome = HealingOutcome.HEALING_FAILED
                event.error_message = "Native rollback replay could not observe the page"
                return
            if not await self._repair_step(
                context, plan.steps[position], native.deopt_trigger, native.steps[-1], callback,
            ):
                return
        event.outcome = HealingOutcome.HEALED_WITH_ROLLBACK
        event.resumed_at_step_index = index + 1
        event.error_message = None

    async def _repair_conditional(
        self, context: _Recovery, anchor: CompiledStep, predicate: BranchPredicate,
        anchor_effect: SideEffectLevel,
    ) -> None:
        page, event, params = context.page, context.event, context.params
        stock = predicate.predicate_type == BranchPredicateType.TEXT_CONTAINS
        if stock and not params.get("query", "").strip():
            event.error_message = "Stock recovery requires a query binding"
            return
        if stock:
            goal = "Return to the catalog with the current search"
            return_guards = [GuardCondition(
                guard_id=f"branch-{anchor.step_index}-catalog", phase=GuardPhase.POST,
                guard_type=GuardType.URL_PATTERN, description="Return to the catalog",
                params={"path_regex": "^/$"},
            )]
        else:
            goal = "Continue past the conditional interstitial"
            return_guards = [guard.model_copy(update={"phase": GuardPhase.POST})
                             for guard in anchor.pre_guards if guard.guard_type == GuardType.URL_PATTERN]
        stages = [CompiledStep(
            step_index=anchor.step_index, semantic_goal=goal, action_type=ActionType.CLICK,
            post_guards=return_guards,
        )]
        if stock:
            stages.append(CompiledStep(
                step_index=anchor.step_index, semantic_goal="Open the cheapest in-stock matching product",
                action_type=ActionType.CLICK, selection_guards=stock_selection_guards(anchor.step_index),
                post_guards=[
                    guard.model_copy(update={"phase": GuardPhase.POST})
                    for guard in anchor.pre_guards if guard.guard_type == GuardType.URL_PATTERN
                ],
            ))
        stages.append(anchor)
        learned: list[BranchActionStep] = []
        for substep in range(self.max_vlm_steps):
            position = len(learned)
            stage = stages[position]
            terminal = stage is anchor
            reselect = stock and position == 1
            value = render_value_template(stage.value_template, params)
            before = await self.observer.observe(
                page, context.artifacts_id, substep, fast_mode=self.fast_vlm_observation,
            )
            image = (await asyncio.to_thread(Path(before.som_screenshot_path).read_bytes)
                     if before.som_screenshot_path else None)
            try:
                response = await self.vlm_client.decide_deopt_action(
                    event.trigger, stage, value, params, before, event.vlm_steps,
                    self.max_vlm_steps - substep, som_image_bytes=image,
                )
            except Exception as exc:
                event.error_message = f"VLM recovery request failed: {exc}"
                return
            action = response.action
            fp = next((fp for fp in before.interactive_elements
                       if fp.som_id == action.target_som_id), None)
            log = DeoptStepLog(
                substep_index=substep, step_index=anchor.step_index, before_url=before.url,
                after_url=before.url, action=action, success=False, vlm_latency_ms=response.latency_ms,
                prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens,
                estimated_cost_usd=self.vlm_client.response_cost_usd(response),
                target_css=fp.css_selector if fp else None, target_text=fp.text if fp else "",
            )
            event.vlm_steps.append(log)
            if context.action_callback is not None:
                await context.action_callback(log)
            if action.action_type in {ActionType.DONE, ActionType.FAIL}:
                log.error_message = action.reasoning or "No conditional recovery action was proposed"
                break
            live = await self.observer.observe(page, fast_mode=True)
            if (before.url, before.dom_hash, before.structured_items) != (
                live.url, live.dom_hash, live.structured_items,
            ):
                log.error_message = "The page changed while the VLM was choosing a branch action"
                continue
            if action.action_type != stage.action_type or action.value != value:
                log.error_message = "Use the expected action and value for this recovery stage"
                continue
            if fp is not None:
                try:
                    if await self.resolver.live_fingerprint(page.locator(fp.css_selector), live) != fp:
                        fp = None
                except PlaywrightError:
                    fp = None
            if (action.target_som_id is not None and fp is None) or (
                fp is None and action.action_type in {ActionType.CLICK, ActionType.FILL,
                                                    ActionType.SELECT_OPTION}
            ):
                log.error_message = "The proposed branch target is no longer visible and enabled"
                continue
            if position == 0 and (fp is None or not is_branch_navigation(fp, stock=stock)):
                log.error_message = "Choose the catalog or interstitial navigation control"
                continue
            if stock and terminal and (fp is None or not is_add_control(fp)):
                log.error_message = "Choose the add-to-cart control for the replacement product"
                continue
            log.selected_item = _item_for(fp, live) if fp else None
            pre = evaluate_pre_guards(stage.pre_guards, live, params)
            selection = evaluate_selection_guards(stage.selection_guards, live, log.selected_item, params)
            if not pre.passed or not selection.passed:
                log.error_message = "\n".join(v.message for v in [*pre.violations, *selection.violations])
                continue
            if reselect and (fp is None or fp.role != "link" or not fp.href):
                log.error_message = "Choose the matching product's detail link"
                continue
            if fp and fp.href:
                origin, destination = urlsplit(live.url), urlsplit(urljoin(live.url, fp.href))
                if (origin.scheme, origin.netloc) != (destination.scheme, destination.netloc):
                    log.error_message = "Conditional recovery requires same-origin navigation"
                    continue
            effect = classify_side_effect(action, fp)
            if terminal and (anchor.requires_human_approval
                             or anchor_effect == SideEffectLevel.IRREVERSIBLE_COMMIT):
                effect = SideEffectLevel.IRREVERSIBLE_COMMIT
            elif terminal and effect == SideEffectLevel.READ_ONLY:
                effect = anchor_effect
            log.side_effect_level = effect
            if stock and not terminal and effect != SideEffectLevel.READ_ONLY:
                log.error_message = "Stock recovery navigation must be read-only"
                continue
            locators = await verify_hot_patch_locators(page, live, fp) if fp else []
            if fp is not None and not locators and not reselect:
                log.error_message = "Could not verify a locator to replay the branch target"
                continue
            if effect == SideEffectLevel.IRREVERSIBLE_COMMIT and not await self._approve(
                context, stage, log, live, fp, context.approval_callback,
            ):
                return
            started = perf_counter()
            log.action_attempted = True
            try:
                await execute_action(
                    page, action, fp, strict_target=True, timeout_ms=self.action_timeout_ms,
                    settle_delay_s=self.settle_delay_s,
                )
                after = await self.observer.observe(page, fast_mode=True)
            except (PlaywrightError, ValueError) as exc:
                log.error_message = str(exc)
                break
            finally:
                log.action_latency_ms = (perf_counter() - started) * 1000
            log.after_url = after.url
            log.dom_delta = compute_dom_delta(live, after)
            post = evaluate_post_guards(stage.post_guards, after, log.dom_delta, params)
            if not post.passed:
                log.error_message = "\n".join(v.message for v in post.violations)
                break
            log.success = True
            learned.append(synthesize_branch_step(stage, fp, locators, effect, reselect_item=reselect))
            if terminal:
                resume = anchor.step_index + 1
                description = "Choose the cheapest available matching product" if stock else goal
                event.hot_patch = apply_conditional_branch_patch(
                    anchor, predicate, learned, resume, description,
                )

                def persist(stored: CompiledPlan) -> None:
                    apply_conditional_branch_patch(
                        stored.steps[anchor.step_index], predicate, learned, resume, description,
                    )

                with suppress(KeyError):
                    self.plan_store.update_plan_in_place(context.plan, mutate=persist)
                event.outcome = HealingOutcome.HEALED_BRANCH_FORKED
                event.resumed_at_step_index = resume
                return
        event.error_message = (event.vlm_steps[-1].error_message if event.vlm_steps else None) or (
            "Conditional recovery exhausted its VLM budget"
        )

    async def _repair_step(
        self, context: _Recovery, step: CompiledStep, trigger: DeoptTrigger,
        failed_record: StepExecutionRecord | None, callback: ApprovalCallback | None,
    ) -> bool:
        event, page = context.event, context.page
        event.outcome = HealingOutcome.HEALING_FAILED
        event.resumed_at_step_index = None
        cause = trigger
        value = render_value_template(step.value_template, context.params)
        effect = failed_record.side_effect_level if failed_record else step.side_effect_level
        if not _retry_safe(step, trigger, failed_record, effect):
            event.error_message = "The action may already have changed application state"
            return False
        blocker: tuple[ElementFingerprint, str] | None = None
        while len(event.vlm_steps) < self.max_vlm_steps:
            substep = len(event.vlm_steps)
            snapshot = await self.observer.observe(
                page, context.artifacts_id, substep, fast_mode=self.fast_vlm_observation,
            )
            image_bytes = (
                await asyncio.to_thread(Path(snapshot.som_screenshot_path).read_bytes)
                if snapshot.som_screenshot_path else None
            )
            try:
                response = await self.vlm_client.decide_deopt_action(
                    trigger, step, value, context.params, snapshot, event.vlm_steps,
                    self.max_vlm_steps - substep, som_image_bytes=image_bytes,
                )
            except Exception as exc:
                event.error_message = f"VLM recovery request failed: {exc}"
                return False
            action = response.action
            log = DeoptStepLog(
                substep_index=substep, step_index=step.step_index,
                before_url=snapshot.url, after_url=snapshot.url,
                action=action, success=False, prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                vlm_latency_ms=response.latency_ms,
                estimated_cost_usd=self.vlm_client.response_cost_usd(response),
            )
            event.vlm_steps.append(log)
            if context.action_callback is not None:
                await context.action_callback(log)
            if action.action_type in {ActionType.DONE, ActionType.FAIL}:
                log.error_message = action.reasoning or action.value or "No recovery action was proposed"
                break

            before = await self.observer.observe(page, fast_mode=True)
            fp = next((fp for fp in snapshot.interactive_elements if fp.som_id == action.target_som_id), None)
            if snapshot.url != before.url or snapshot.dom_hash != before.dom_hash:
                log.error_message = "The page changed while the VLM was choosing a target"
                continue
            if action.target_som_id is not None:
                live_fp = None
                if fp is not None:
                    with suppress(PlaywrightError):
                        live_fp = await self.resolver.live_fingerprint(
                            page.locator(fp.css_selector), before,
                        )
                if live_fp is None or live_fp != fp:
                    log.error_message = "The proposed target is no longer visible and enabled"
                    continue
            log.target_css = fp.css_selector if fp else None
            log.target_text = fp.text if fp else ""
            is_blocker = bool(
                fp and action.action_type == ActionType.CLICK
                and is_blocker_dismiss_element(fp, step) and await is_safe_dismiss_target(page, fp)
            )
            log.classified_as_blocker_dismiss = is_blocker
            log.side_effect_level = classify_side_effect(action, fp)
            if not is_blocker:
                targeted_key = step.action_type == ActionType.PRESS_KEY and any(
                    loc.expr != "body" for loc in step.polymorphic_locators
                )
                if (action.action_type != step.action_type or action.value != value
                        or (fp is None and targeted_key)):
                    log.error_message = "Recovery must use the compiled action and value"
                    continue
                pre = evaluate_pre_guards(step.pre_guards, before, context.params)
                log.selected_item = _item_for(fp, before) if fp else None
                selection = evaluate_selection_guards(
                    step.selection_guards, before, log.selected_item, context.params,
                )
                if not pre.passed or not selection.passed:
                    log.error_message = "\n".join(v.message for v in [*pre.violations, *selection.violations])
                    continue
                if (step.requires_human_approval or effect == SideEffectLevel.IRREVERSIBLE_COMMIT):
                    log.side_effect_level = SideEffectLevel.IRREVERSIBLE_COMMIT
                elif effect == SideEffectLevel.REVERSIBLE_WRITE and log.side_effect_level == SideEffectLevel.READ_ONLY:
                    log.side_effect_level = effect

            if (trigger.reason == DeoptReason.POST_GUARD_VIOLATION and not is_blocker
                    and is_replay_barrier(action.action_type, log.side_effect_level)
                    and trigger.current_dom_hash != before.dom_hash):
                log.error_message = "The application state changed before the guarded retry"
                break

            verified_locators = (
                await verify_hot_patch_locators(page, before, fp)
                if fp is not None and not is_blocker and cause.reason != DeoptReason.POST_GUARD_VIOLATION
                else []
            )
            if log.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT:
                if not _retry_safe(step, trigger, failed_record, log.side_effect_level):
                    log.error_message = "The irreversible action may already have been dispatched"
                    break
                if not await self._approve(context, step, log, before, fp, callback):
                    return False
            action_started = perf_counter()
            log.action_attempted = True
            try:
                await execute_action(
                    page, action, fp, strict_target=True, timeout_ms=self.action_timeout_ms,
                    settle_delay_s=self.settle_delay_s,
                )
                after = await self.observer.observe(page, fast_mode=True)
            except (PlaywrightError, ValueError) as exc:
                log.error_message = str(exc)
                log.after_url = page.url
                if log.side_effect_level != SideEffectLevel.READ_ONLY:
                    break
                continue
            finally:
                log.action_latency_ms = (perf_counter() - action_started) * 1000
            log.after_url = after.url
            log.dom_delta = compute_dom_delta(before, after)
            if is_blocker:
                if not fp or any(element.css_selector == fp.css_selector for element in after.interactive_elements):
                    log.error_message = "The dismissal control is still visible"
                    continue
                log.success = True
                blocker = fp, before.url
                native = await self.tier2.execute_on_page(
                    page, context.plan, context.params, start_step_index=step.step_index,
                    stop_step_index=step.step_index + 1, approval_callback=callback,
                )
                event.native_steps.extend(native.steps)
                if native.status == ExecutionStatus.SUCCESS:
                    return self._finish_heal(context, step, trigger, None, blocker, [])
                if native.pending_approval:
                    event.pending_approval = native.pending_approval
                    event.outcome = HealingOutcome.APPROVAL_REQUIRED
                    return False
                if native.deopt_trigger is None:
                    log.error_message = "Could not observe the page after dismissal"
                    break
                trigger, failed_record = native.deopt_trigger, native.steps[-1]
                effect = failed_record.side_effect_level
                if not _retry_safe(step, trigger, failed_record, effect):
                    log.error_message = "The action after dismissal may already have changed state"
                    break
                continue

            delta = log.dom_delta
            if (trigger.reason == DeoptReason.POST_GUARD_VIOLATION and failed_record is not None
                    and failed_record.after_url == before.url
                    and trigger.current_dom_hash == before.dom_hash):
                # The first attempt may have changed the URL before its write was dropped.
                # Keep per-action telemetry and evaluate transitions over the whole recovery.
                delta = delta.model_copy(update={
                    "prev_url": failed_record.before_url,
                    "url_changed": failed_record.before_url != after.url,
                    "dom_hash_changed": (
                        failed_record.before_dom_hash != after.dom_hash
                        if failed_record.before_dom_hash else delta.dom_hash_changed
                    ),
                })
            post = evaluate_post_guards(step.post_guards, after, delta, context.params)
            if post.passed:
                log.success = True
                failed_exprs = (
                    [a.expr for a in failed_record.locator_attempts if not a.matched]
                    if failed_record else [loc.expr for loc in step.polymorphic_locators]
                )
                return self._finish_heal(
                    context, step, cause, fp, blocker, failed_exprs, verified_locators,
                )
            log.error_message = "\n".join(v.message for v in post.violations)
            retry_trigger = trigger.model_copy(update={
                "reason": DeoptReason.POST_GUARD_VIOLATION, "violations": post.violations,
                "current_url": after.url, "current_dom_hash": after.dom_hash,
            })
            if not _retry_safe(step, retry_trigger, None, log.side_effect_level):
                break
            trigger = retry_trigger
        event.error_message = (
            event.vlm_steps[-1].error_message if event.vlm_steps else None
        ) or "Localized recovery exhausted its VLM budget"
        return False

    async def _approve(
        self, context: _Recovery, step: CompiledStep, log: DeoptStepLog,
        before: PageSnapshot, fp: ElementFingerprint | None, callback: ApprovalCallback | None,
    ) -> bool:
        request = ApprovalRequest(
            plan_id=context.plan.plan_id, task_family=context.plan.task_family,
            step_index=step.step_index, semantic_goal=step.semantic_goal,
            action_type=log.action.action_type, current_url=before.url,
            side_effect_level=SideEffectLevel.IRREVERSIBLE_COMMIT,
            target_text=log.target_text, bound_params=context.params,
            numeric_landmarks=before.numeric_landmarks,
        )
        granted = False
        if callback is not None:
            try:
                decision = callback(request.model_copy(deep=True))
                granted = bool(await decision if isawaitable(decision) else decision)
                if granted:
                    latest = await self.observer.observe(context.page, fast_mode=True)
                    live = await self.resolver.live_fingerprint(
                        context.page.locator(fp.css_selector), latest,
                    ) if fp else None
                    granted = (latest.url == before.url and latest.dom_hash == before.dom_hash
                               and latest.structured_items == before.structured_items and live == fp)
                    if not granted:
                        log.error_message = "The page changed while approval was pending"
                        request.current_url = latest.url
                        request.numeric_landmarks = latest.numeric_landmarks
                        request.target_text = live.text if live else ""
            except Exception as exc:
                granted = False
                log.error_message = f"Could not confirm approval: {exc}"
        if not granted:
            log.error_message = log.error_message or "Human approval required"
            context.event.pending_approval = request
            context.event.outcome = HealingOutcome.APPROVAL_REQUIRED
        return granted

    def _finish_heal(
        self, context: _Recovery, step: CompiledStep, trigger: DeoptTrigger,
        fp: ElementFingerprint | None, blocker: tuple[ElementFingerprint, str] | None,
        failed_exprs: list[str], verified_locators: list[PolymorphicLocator] | None = None,
    ) -> bool:
        event = context.event
        event.resumed_at_step_index = step.step_index + 1
        event.error_message = None
        existing = {(loc.strategy, loc.expr) for loc in step.polymorphic_locators}
        same_target = fp is not None and any(
            (loc.strategy, loc.expr) in existing
            for loc in synthesize_hot_patch_locators(fp)
        )
        if blocker and (fp is None or same_target):
            dismiss_fp, url = blocker
            event.hot_patch = apply_transient_blocker_patch(context.plan, dismiss_fp, url)
            event.hot_patch.target_step_index = step.step_index
            event.outcome = HealingOutcome.HEALED_TRANSIENT_BLOCKER

            def patch(stored: CompiledPlan) -> None:
                apply_transient_blocker_patch(stored, dismiss_fp, url)

        elif fp is not None and trigger.reason != DeoptReason.POST_GUARD_VIOLATION:
            event.outcome = HealingOutcome.HEALED_PERMANENT_DRIFT
            if not verified_locators:
                event.hot_patch = HotPatchRecord(
                    target_step_index=step.step_index, patch_type="none",
                    summary="Recovered the action without finding a unique replacement locator",
                )
                return True
            event.hot_patch = apply_permanent_locator_patch(
                step, fp, failed_exprs, verified_locators=verified_locators,
            )

            def patch(stored: CompiledPlan) -> None:
                apply_permanent_locator_patch(
                    stored.steps[step.step_index], fp, failed_exprs,
                    verified_locators=verified_locators,
                )

        else:
            event.outcome = HealingOutcome.HEALED_STATE_RETRY
            event.hot_patch = HotPatchRecord(
                target_step_index=step.step_index, patch_type="none",
                summary="Localized retry satisfied post-guards",
            )
            return True
        with suppress(KeyError):
            self.plan_store.update_plan_in_place(context.plan, mutate=patch)
        return True
