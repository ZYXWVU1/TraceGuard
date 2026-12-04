from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import cycle, islice
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

import httpx
from playwright.async_api import BrowserContext, Page, async_playwright
from playwright.async_api import Error as PlaywrightError

from target_apps.office_supply_app.data import ITEMS
from target_apps.shop_app.data import PRODUCTS
from traceguard.chaos import CHAOS_PRESETS, PERMANENT_DRIFT, SemanticChaosMutator
from traceguard.compiler import MultiTraceCompiler
from traceguard.core.actions import classify_side_effect
from traceguard.core.interpreter import Tier0Interpreter
from traceguard.core.observer import Observer
from traceguard.runtime.locator_resolver import PolymorphicLocatorResolver
from traceguard.runtime.orchestrator import TraceGuardRuntime
from traceguard.schemas.benchmark import (
    SKIPPED_PLAN_INVALIDATED,
    AmortizedRunPoint,
    BaselineAggregate,
    BaselineName,
    BenchmarkDeoptOutcome,
    BenchmarkReport,
    ChaosConfig,
    ChaosType,
    PlanInvalidation,
    TrialRecord,
)
from traceguard.schemas.deopt import DeoptEvent, DeoptStepLog
from traceguard.schemas.execution import DeoptTrigger, ExecutionStatus, StepExecutionRecord
from traceguard.schemas.plan import CompiledPlan
from traceguard.schemas.telemetry import SideEffectLevel, TraceStatus, TraceStep
from traceguard.storage.plan_store import PlanStore
from traceguard.storage.trace_store import TraceStore
from traceguard.vlm.base import BaseVLMClient

from .baselines import Emit, NaiveCacheRunner, ReplayResult, StaticPlaywrightRunner
from .report import write_report, write_report_json

TASK_FAMILY = "add_cheapest_to_cart"
QUERIES = ("audio", "keyboard", "mouse", "monitor")
TRAINING_QUERIES = ("keyboard", "mouse", "monitor")
_AMORTIZED = (BaselineName.PURE_VLM, BaselineName.NAIVE_CACHE, BaselineName.TRACEGUARD_2_0)
_SETTLE_DELAY_S = 0.015


async def _no_commit(page, snapshot, action, target, step_index) -> bool:
    return classify_side_effect(action, target) != SideEffectLevel.IRREVERSIBLE_COMMIT


def _expected_item(query: str):
    # The fixture inventories are the oracle, independent of the observed or altered DOM.
    query = query.strip().casefold()
    return min(
        (item for item in (*PRODUCTS.values(), *ITEMS.values())
         if query and any(query in value.casefold() for value in (item.name, item.category))),
        key=lambda item: item.price,
    )


def _aggregate(
    records: Sequence[TrialRecord], key: tuple[BaselineName, str],
) -> BaselineAggregate:
    latencies = sorted(record.latency_ms for record in records)
    return BaselineAggregate(
        baseline=key[0], chaos_type=key[1], total_trials=len(records),
        true_success_rate=mean(record.true_success for record in records),
        silent_failure_rate=mean(record.silent_failure for record in records),
        safe_halt_rate=mean(record.safe_halt for record in records),
        p50_latency_ms=median(latencies), p95_latency_ms=latencies[ceil(0.95 * len(records)) - 1],
        mean_latency_ms=mean(latencies), mean_llm_tokens=mean(record.llm_tokens for record in records),
        total_llm_tokens=sum(record.llm_tokens for record in records),
        estimated_cost_usd=sum(record.estimated_cost_usd for record in records),
    )


class BenchmarkRunner:
    def __init__(
        self, shop_base_url: str, vlm_client: BaseVLMClient, data_dir: Path | str,
        headless: bool = True,
    ) -> None:
        self.shop_base_url = shop_base_url.rstrip("/")
        self.start_url = self.shop_base_url + "/"
        self.vlm_client = vlm_client
        self.headless = headless
        self.data_dir = Path(data_dir)
        self.observer = Observer(data_dir)
        self.trace_store = TraceStore(data_dir)
        self.plan_store = PlanStore(data_dir)
        self.isolated_plan_store = PlanStore(self.data_dir / "isolated")
        fast_mode = vlm_client.backend_name == "mock"
        self.interpreter = Tier0Interpreter(
            self.observer, vlm_client, self.trace_store, fast_mode=fast_mode,
            settle_delay_s=_SETTLE_DELAY_S, action_gate=_no_commit,
        )

    @asynccontextmanager
    async def browser(self) -> AsyncIterator[BrowserContext]:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=self.headless)
            try:
                context = await browser.new_context(viewport={"width": 1280, "height": 800})
                try:
                    yield context
                finally:
                    await context.close()
            finally:
                await browser.close()

    async def reset(self, client: httpx.AsyncClient | None = None) -> None:
        async with (nullcontext(client) if client else httpx.AsyncClient()) as state_client:
            (await state_client.post(f"{self.shop_base_url}/api/reset")).raise_for_status()

    @asynccontextmanager
    async def _page(
        self, browser: BrowserContext, configs: Sequence[ChaosConfig] = (),
    ) -> AsyncIterator[Page]:
        page = await browser.new_page()
        page.set_default_navigation_timeout(10_000)
        chaos = SemanticChaosMutator()
        try:
            await chaos.attach(page, configs)
            await page.goto(self.start_url, wait_until="domcontentloaded")
            yield page
        finally:
            await page.close()

    @staticmethod
    def _instruction(query: str) -> str:
        return (
            f"Add exactly one cheapest item matching {query!r} to the cart or basket. "
            "Use the search and low-to-high price sort. Verify the cart count increased by one."
        )

    async def prepare(
        self, browser: BrowserContext, queries: Sequence[str] = TRAINING_QUERIES,
        emit: Emit | None = None,
    ) -> CompiledPlan:
        traces = []
        async with httpx.AsyncClient() as client:
            for query in queries:
                await self.reset(client)
                async with self._page(browser) as page:
                    trace = await self.interpreter.run_on_page(
                        page, self._instruction(query), TASK_FAMILY, {"query": query},
                    )
                if trace.status != TraceStatus.SUCCESS:
                    raise RuntimeError(f"Training query {query!r} failed: {trace.final_answer}")
                if not self._cart_passes(await self._state(client), _expected_item(query)):
                    raise RuntimeError(f"Training query {query!r} produced an incorrect cart")
                traces.append(trace)
                if emit is not None:
                    await emit({"event": "training_trace", "phase_badge": "TIER 0 VLM",
                                "query": query, "trace_id": trace.trace_id,
                                "latency_ms": trace.total_latency_ms,
                                "llm_tokens": trace.total_prompt_tokens + trace.total_completion_tokens})
        plan = MultiTraceCompiler().compile(TASK_FAMILY, traces, self.plan_store.next_version(TASK_FAMILY))
        self.plan_store.save_plan(plan)
        return plan

    async def _state(self, client: httpx.AsyncClient) -> dict:
        return (await client.get(f"{self.shop_base_url}/api/state")).raise_for_status().json()

    @staticmethod
    def _cart_passes(state: dict, expected) -> bool:
        cart = state["cart"]
        return (
            state["cart_count"] == 1 and len(cart) == 1 and cart[0]["quantity"] == 1
            and cart[0]["product_id"] == expected.id
            and cart[0]["unit_price"] == float(expected.price) and not state.get("orders")
        )

    async def _execute(
        self, page: Page, plan: CompiledPlan, query: str, baseline: BaselineName,
        plan_store: PlanStore | None, selector_cache: dict[int, str] | None, emit: Emit | None,
    ) -> tuple[ReplayResult, str]:
        params = {"query": query}
        tokens = 0

        async def send_trace_step(step: TraceStep) -> None:
            nonlocal tokens
            tokens += step.prompt_tokens + step.completion_tokens
            await emit({"event": "step", "phase_badge": "TIER 0 VLM", "step_index": step.step_index,
                        "action": step.action.action_type.value, "llm_tokens": tokens,
                        "locator_strategy": "som" if step.target_fingerprint else None,
                        "success": step.success})

        async def send_native_step(step: StepExecutionRecord) -> None:
            checks = [guard for guard in (
                step.pre_guard_result, step.selection_guard_result, step.post_guard_result,
            ) if guard is not None]
            violation = any(not guard.passed for guard in checks)
            await emit({
                "event": "step", "phase_badge": "GUARD VIOLATION" if violation else "TIER 2 FAST PATH",
                "step_index": step.step_index, "action": step.semantic_goal,
                "locator_strategy": step.matched_locator_strategy,
                "guard_status": "failed" if violation else "passed" if checks else None,
                "guard_checks": [g.model_dump(mode="json") for g in checks],
                "llm_tokens": tokens, "success": step.success,
            })

        async def send_deopt(update: DeoptTrigger | DeoptStepLog | DeoptEvent) -> None:
            nonlocal tokens
            if isinstance(update, DeoptTrigger):
                await emit({"event": "deopt", "phase_badge": "DEOPT HEALING",
                            "deopt_event": update.reason, "step_index": update.failed_step_index,
                            "llm_tokens": tokens})
                return
            if isinstance(update, DeoptStepLog):
                tokens += update.prompt_tokens + update.completion_tokens
                await emit({
                    "event": "recovery_action", "phase_badge": "DEOPT HEALING",
                    "step_index": update.step_index, "action": update.action.action_type.value,
                    "locator_strategy": "som", "llm_tokens": tokens,
                })
                return
            await emit({
                "event": "recovery", "phase_badge": (
                    "OSR RESUME" if update.resumed_at_step_index is not None else "DEOPT HEALING"
                ),
                "step_index": update.resumed_at_step_index, "deopt_event": update.outcome,
                "hot_patch": update.hot_patch.model_dump(mode="json") if update.hot_patch else None,
                "llm_tokens": tokens,
            })

        if baseline == BaselineName.PURE_VLM:
            trace = await self.interpreter.run_on_page(
                page, self._instruction(query), TASK_FAMILY, params,
                step_callback=send_trace_step if emit else None,
            )
            return ReplayResult(
                trace.status == TraceStatus.SUCCESS, trace.total_prompt_tokens + trace.total_completion_tokens,
                notes=trace.final_answer or "",
                estimated_cost_usd=sum(step.estimated_cost_usd for step in trace.steps),
            ), "tier0_exploration"
        if baseline == BaselineName.TRACEGUARD_2_0:
            runtime = TraceGuardRuntime(
                self.observer, self.vlm_client, self.trace_store, plan_store or self.isolated_plan_store,
                settle_delay_s=_SETTLE_DELAY_S, fast_vlm_observation=self.vlm_client.backend_name == "mock",
                resolver=PolymorphicLocatorResolver(per_locator_timeout_ms=125), action_timeout_ms=500,
            )
            run = await runtime.execute_on_page(
                page, plan, self.start_url, params,
                step_callback=send_native_step if emit else None,
                deopt_callback=send_deopt if emit else None,
            )
            invalidation = None
            if run.plan_invalidated:
                invalidation = PlanInvalidation(
                    runtime_run_id=run.run_id, reason=run.error_message,
                    plan_step_count=len(plan.steps), policy=asdict(runtime.invalidation_policy),
                    terminal_trigger=run.terminal_deopt_trigger,
                    deopt_events=[BenchmarkDeoptOutcome(
                        trigger=event.trigger, outcome=event.outcome,
                        resumed_at_step_index=event.resumed_at_step_index,
                        error_message=event.error_message,
                    ) for event in run.deopt_events],
                )
            return ReplayResult(
                reported_success=run.status == ExecutionStatus.SUCCESS,
                llm_tokens=run.total_llm_tokens, deopt_events=len(run.deopt_events),
                hot_patches_applied=run.hot_patches_applied,
                transient_blockers_dismissed=run.transient_blockers_auto_dismissed + sum(
                    log.classified_as_blocker_dismiss and log.success
                    for event in run.deopt_events for log in event.vlm_steps
                ), notes=run.error_message or "", estimated_cost_usd=run.estimated_cost_usd,
                plan_invalidation=invalidation,
            ), run.execution_mode.value
        runner = (StaticPlaywrightRunner() if baseline == BaselineName.STATIC_PLAYWRIGHT
                  else NaiveCacheRunner(self.observer, self.vlm_client, selector_cache=selector_cache,
                                        settle_delay_s=_SETTLE_DELAY_S))
        result = await runner.run(page, plan, params, emit)
        return result, "selector_recovery" if result.deopt_events else "static_replay"

    async def run_trial(
        self, browser: BrowserContext, plan: CompiledPlan, query: str, baseline: BaselineName,
        configs: Sequence[ChaosConfig] = (), *, plan_store: PlanStore | None = None,
        selector_cache: dict[int, str] | None = None, emit: Emit | None = None,
        state_client: httpx.AsyncClient | None = None,
    ) -> tuple[TrialRecord, str]:
        expected = _expected_item(query)
        kinds = [config.chaos_type for config in configs if config.chaos_type != ChaosType.NONE]
        kind = kinds[0] if kinds else ChaosType.NONE
        trial_plan = plan.model_copy(deep=True)
        async with (nullcontext(state_client) if state_client else httpx.AsyncClient()) as client:
            await self.reset(client)
            started = perf_counter()

            async def timed_emit(event: dict) -> None:
                await emit({"latency_ms": (perf_counter() - started) * 1000, **event})

            try:
                async with self._page(browser, configs) as page:
                    result, mode = await self._execute(
                        page, trial_plan, query, baseline, plan_store, selector_cache,
                        timed_emit if emit else None,
                    )
            except PlaywrightError as exc:
                result, mode = ReplayResult(notes=str(exc)), "failed"
            latency = (perf_counter() - started) * 1000
            state = await self._state(client)

        passed = self._cart_passes(state, expected)
        actual = [item["product_id"] for item in state["cart"]]
        wrong_write = any(item_id != expected.id for item_id in actual) or bool(
            state.get("orders") or state["cart_count"] > 1
        )
        return TrialRecord(
            trial_id=uuid4().hex, baseline=baseline,
            scenario_name="+".join(k.value for k in kinds) or kind.value,
            chaos_type=kind, query=query, expected_item_id=expected.id,
            expected_price=float(expected.price), reported_success=result.reported_success,
            ground_truth_passed=passed, true_success=result.reported_success and passed,
            silent_failure=result.reported_success and not passed,
            safe_halt=not result.reported_success and not wrong_write,
            latency_ms=latency, llm_tokens=result.llm_tokens, deopt_events=result.deopt_events,
            hot_patches_applied=result.hot_patches_applied,
            transient_blockers_dismissed=result.transient_blockers_dismissed,
            actual_cart_item_ids=actual, notes=result.notes,
            estimated_cost_usd=result.estimated_cost_usd, plan_invalidation=result.plan_invalidation,
        ), mode

    async def run_chaos_suite(
        self, browser: BrowserContext, plan: CompiledPlan, *, quick: bool = True,
    ) -> list[TrialRecord]:
        queries = QUERIES[:2] if quick else QUERIES
        trials = []
        async with httpx.AsyncClient() as client:
            for config in CHAOS_PRESETS.values():
                for query in queries:
                    for baseline in BaselineName:
                        trial, _ = await self.run_trial(
                            browser, plan, query, baseline, (config,), state_client=client,
                        )
                        trials.append(trial)
        return trials

    async def run_amortized_suite(
        self, browser: BrowserContext, plan: CompiledPlan, *,
        on_point: Callable[[AmortizedRunPoint], None] | None = None,
    ) -> list[AmortizedRunPoint]:
        store = PlanStore(self.data_dir / "amortized" / uuid4().hex)
        store.save_plan(plan.model_copy(deep=True))
        points = []
        async with httpx.AsyncClient() as client:
            for baseline in _AMORTIZED:
                points.extend(await self._amortized_baseline(
                    browser, plan, baseline, store, client, on_point=on_point,
                ))
        return points

    async def _amortized_baseline(
        self, browser: BrowserContext, plan: CompiledPlan, baseline: BaselineName,
        store: PlanStore, client: httpx.AsyncClient, *,
        on_point: Callable[[AmortizedRunPoint], None] | None = None,
    ) -> list[AmortizedRunPoint]:
        points = []
        elapsed = 0.0
        tokens = 0
        cache: dict[int, str] = {}
        guarded = baseline == BaselineName.TRACEGUARD_2_0
        for number, query in enumerate(islice(cycle(QUERIES), 10), 1):
            current_plan = store.load_plan(plan.plan_id) if guarded else plan
            if guarded and current_plan.is_invalidated:
                point = AmortizedRunPoint(
                    run_number=number, baseline=baseline, query=query, drift_injected=False,
                    true_success=False, silent_failure=False, latency_ms=None, llm_tokens=None,
                    cumulative_latency_ms=elapsed, cumulative_llm_tokens=tokens,
                    execution_mode=SKIPPED_PLAN_INVALIDATED, estimated_cost_usd=None,
                )
            else:
                drift = number >= 5
                trial, mode = await self.run_trial(
                    browser, current_plan, query, baseline, PERMANENT_DRIFT.configs if drift else (),
                    plan_store=store if guarded else None, selector_cache=cache, state_client=client,
                )
                elapsed += trial.latency_ms
                tokens += trial.llm_tokens
                point = AmortizedRunPoint(
                    run_number=number, baseline=baseline, query=query, drift_injected=drift,
                    true_success=trial.true_success, silent_failure=trial.silent_failure,
                    latency_ms=trial.latency_ms, cumulative_latency_ms=elapsed,
                    llm_tokens=trial.llm_tokens, cumulative_llm_tokens=tokens, execution_mode=mode,
                    estimated_cost_usd=trial.estimated_cost_usd, plan_invalidation=trial.plan_invalidation,
                )
            points.append(point)
            if on_point is not None:
                on_point(point)
        return points

    async def run(self, output_dir: Path | str, *, quick: bool = True) -> BenchmarkReport:
        output_path = Path(output_dir)
        async with self.browser() as browser:
            plan = await self.prepare(browser)
            trials = await self.run_chaos_suite(browser, plan, quick=quick)
            report = self._reliability_report(plan, trials, quick=quick)
            write_report_json(report, output_path)

            def checkpoint_point(point: AmortizedRunPoint) -> None:
                report.amortized_points.append(point)
                write_report_json(report, output_path)

            await self.run_amortized_suite(browser, plan, on_point=checkpoint_point)
        report.metadata["status"] = "complete"
        write_report(report, output_path)
        return report

    def _reliability_report(
        self, plan: CompiledPlan, trials: list[TrialRecord], *, quick: bool,
    ) -> BenchmarkReport:
        groups = defaultdict(list)
        for trial in trials:
            groups[trial.baseline, "all"].append(trial)
            groups[trial.baseline, trial.chaos_type.value].append(trial)
        return BenchmarkReport(
            report_id=uuid4().hex, created_at_iso=datetime.now(UTC).isoformat(),
            vlm_backend=self.vlm_client.backend_name, chaos_trials=trials,
            aggregates_by_baseline=[_aggregate(groups[name, "all"], (name, "all"))
                                    for name in BaselineName],
            aggregates_by_chaos=[_aggregate(groups[name, kind.value], (name, kind.value))
                                 for kind in ChaosType for name in BaselineName],
            metadata={"status": "in_progress", "profile": "quick" if quick else "full",
                      "shop_url": self.shop_base_url,
                      "headless": self.headless, "training_queries": list(TRAINING_QUERIES),
                      "plan_id": plan.plan_id, "modal_delay_ms": CHAOS_PRESETS[ChaosType.MODAL_TIMING].render_delay_ms,
                      "latency_scope": "Page setup, navigation, execution and teardown; excludes browser launch, reset and backend audit",
                      "token_accounting": "scripted" if self.vlm_client.backend_name == "mock" else "provider"},
        )
