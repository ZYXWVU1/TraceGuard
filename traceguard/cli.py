import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated
from urllib.parse import urljoin

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Column, Table
from rich.text import Text

from traceguard.compiler.exceptions import CompilationError
from traceguard.config import Settings
from traceguard.core.interpreter import Tier0Interpreter
from traceguard.core.observer import Observer
from traceguard.runtime.exceptions import RoutingError
from traceguard.runtime.executor import Tier2Executor
from traceguard.runtime.orchestrator import TraceGuardRuntime
from traceguard.runtime.router import LocalIntentRouter
from traceguard.schemas.deopt import TieredRunResult
from traceguard.schemas.execution import ExecutionResult, ExecutionStatus
from traceguard.schemas.telemetry import RawTrace, TraceStatus
from traceguard.sdk import TraceGuard, open_vlm_client
from traceguard.storage.execution_store import ExecutionStore
from traceguard.storage.plan_store import PlanStore, PlanVersionConflictError
from traceguard.storage.trace_store import TraceStore
from traceguard.vlm.base import BaseVLMClient

app = typer.Typer(help="Run and inspect TraceGuard browser traces.", no_args_is_help=True)
console = Console()
_INSTRUCTIONS = {
    "add_cheapest_to_cart": "Add the cheapest {query} to the cart.",
    "checkout_cheapest_item": "Check out with the cheapest {query}.",
}


class VLMMode(str, Enum):
    MOCK = "mock"
    OPENAI = "openai"


class CassetteMode(str, Enum):
    AUTO = "auto"
    RECORD = "record"
    REPLAY = "replay"


VCRModeOption = Annotated[CassetteMode, typer.Option(help="Auto, record, or replay VLM responses.")]
VCRDirectoryOption = Annotated[Path | None, typer.Option(help="Directory for cassette.json.")]


def _cassette_path(settings: Settings, mode: CassetteMode, directory: Path | None) -> Path | None:
    if directory is None and mode == CassetteMode.AUTO:
        return None
    return (directory or settings.data_dir / "vcr") / "cassette.json"


@asynccontextmanager
async def _vlm_client(
    mode: VLMMode, settings: Settings, vcr_mode: CassetteMode, vcr_dir: Path | None,
) -> AsyncIterator[BaseVLMClient]:
    async with open_vlm_client(
        mode.value, settings, _cassette_path(settings, vcr_mode, vcr_dir), vcr_mode.value,
    ) as client:
        yield client


@asynccontextmanager
async def _interpreter(
    mode: VLMMode, vcr_mode: CassetteMode, vcr_dir: Path | None,
) -> AsyncIterator[Tier0Interpreter]:
    settings = Settings()
    async with _vlm_client(mode, settings, vcr_mode, vcr_dir) as client:
        yield Tier0Interpreter(
            Observer(settings.data_dir), client, TraceStore(settings.data_dir),
            settings.max_steps, navigation_timeout_ms=settings.navigation_timeout_ms,
        )


def _parse_params(params: list[str] | None) -> dict[str, str]:
    values = {}
    for param in params or []:
        key, separator, value = param.partition("=")
        if not separator or not key.strip():
            raise typer.BadParameter("Expected key=value", param_hint="--param")
        values[key.strip()] = value
    return values


@app.command()
def serve_shop(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Serve the local ByteMart storefront."""
    uvicorn.run("target_apps.shop_app.app:app", host=host, port=port, ws="none")


@app.command()
def serve_office(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8001,
) -> None:
    """Serve the attribute-free DeskDepot testbed."""
    uvicorn.run("target_apps.office_supply_app.app:app", host=host, port=port, ws="none")


@app.command()
def serve_spa(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8002,
) -> None:
    """Serve the asynchronous PulseTech storefront."""
    uvicorn.run("target_apps.spa_shop_app.app:app", host=host, port=port, ws="none")


@app.command()
def serve_mcp(
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
    vcr_mode: VCRModeOption = CassetteMode.AUTO,
    vcr_dir: VCRDirectoryOption = None,
) -> None:
    """Expose compiled plans over MCP using stdio."""
    from traceguard.mcp_server import TraceGuardMCPServer

    settings = Settings()
    sdk = TraceGuard(
        data_dir=settings.data_dir, vlm_mode=vlm_mode.value, headless=headless,
        vcr_cassette=_cassette_path(settings, vcr_mode, vcr_dir), vcr_mode=vcr_mode.value,
    )
    asyncio.run(TraceGuardMCPServer(sdk).serve_stdio())


@app.command()
def serve_demo(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8080,
    shop_url: Annotated[str, typer.Option()] = "http://127.0.0.1:8000",
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    vcr_mode: VCRModeOption = CassetteMode.AUTO,
    vcr_dir: VCRDirectoryOption = None,
) -> None:
    """Serve the live benchmark dashboard and WebSocket event stream."""
    from traceguard.visualizer import create_app

    async def serve() -> None:
        settings = Settings()
        async with _vlm_client(vlm_mode, settings, vcr_mode, vcr_dir) as client:
            demo = create_app(shop_url, client, settings.data_dir / "demo")
            await uvicorn.Server(uvicorn.Config(demo, host=host, port=port, ws="wsproto")).serve()

    asyncio.run(serve())


@app.command()
def benchmark(
    url: Annotated[str, typer.Option()] = "http://127.0.0.1:8000",
    output_dir: Annotated[Path, typer.Option()] = Path(".traceguard_data/benchmarks/latest"),
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    quick: Annotated[bool, typer.Option("--quick/--full")] = True,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
    vcr_mode: VCRModeOption = CassetteMode.AUTO,
    vcr_dir: VCRDirectoryOption = None,
) -> None:
    """Measure live reliability and amortized cost, then write charts and reports."""
    from traceguard.benchmark import BenchmarkRunner
    from traceguard.benchmark.charts import LABELS
    from traceguard.schemas.benchmark import BenchmarkReport

    async def run() -> BenchmarkReport:
        settings = Settings()
        async with _vlm_client(vlm_mode, settings, vcr_mode, vcr_dir) as client:
            runner = BenchmarkRunner(url, client, settings.data_dir / "benchmarks" / "runs", headless)
            return await runner.run(output_dir, quick=quick)

    try:
        report = asyncio.run(run())
    except (httpx.HTTPError, CompilationError, RuntimeError) as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1) from exc

    table = Table(
        title=f"ByteMart reliability ({report.vlm_backend}, {report.metadata['profile']}, "
        f"{len(report.chaos_trials)} trials)"
    )
    table.add_column("Baseline", no_wrap=True)
    for heading in ("Success", "Silent failure", "Safe halt", "p50", "Tokens"):
        table.add_column(heading, justify="right", no_wrap=True)
    for row in report.aggregates_by_baseline:
        table.add_row(
            LABELS[row.baseline], f"{row.true_success_rate:.1%}",
            f"{row.silent_failure_rate:.1%}", f"{row.safe_halt_rate:.1%}",
            f"{row.p50_latency_ms:.0f} ms", f"{row.mean_llm_tokens:,.0f}",
        )
    console.print(table)
    console.print(f"Benchmark artifacts written to {output_dir.resolve()}", markup=False)


@app.command()
def run_tier0(
    url: Annotated[str, typer.Option()],
    instruction: Annotated[str, typer.Option()],
    task_family: Annotated[str | None, typer.Option()] = None,
    param: Annotated[list[str] | None, typer.Option(help="Repeatable key=value parameter.")] = None,
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
    vcr_mode: VCRModeOption = CassetteMode.AUTO,
    vcr_dir: VCRDirectoryOption = None,
) -> None:
    """Run one exploratory Tier 0 trace."""
    params = _parse_params(param)

    async def run() -> RawTrace:
        async with _interpreter(vlm_mode, vcr_mode, vcr_dir) as interpreter:
            return await interpreter.run(instruction, url, task_family, params, headless)

    trace = asyncio.run(run())
    console.print(f"{trace.trace_id}  {trace.status.value}  {len(trace.steps)} steps", markup=False)
    if trace.final_answer:
        console.print(trace.final_answer, markup=False)
    if trace.status != TraceStatus.SUCCESS:
        raise typer.Exit(1)


@app.command()
def collect_family(
    url: Annotated[str, typer.Option()],
    task_family: Annotated[str, typer.Option()],
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
    vcr_mode: VCRModeOption = CassetteMode.AUTO,
    vcr_dir: VCRDirectoryOption = None,
) -> None:
    """Reset ByteMart and collect separate keyboard, mouse, and monitor traces."""
    instruction = _INSTRUCTIONS.get(task_family)
    if instruction is None:
        raise typer.BadParameter(f"Choose one of {', '.join(_INSTRUCTIONS)}",
                                 param_hint="--task-family")

    async def collect() -> list[RawTrace]:
        traces = []
        async with (
            _interpreter(vlm_mode, vcr_mode, vcr_dir) as interpreter,
            httpx.AsyncClient(timeout=10) as http,
        ):
            for query in ("keyboard", "mouse", "monitor"):
                reset = await http.post(urljoin(url, "/api/reset"))
                reset.raise_for_status()
                traces.append(await interpreter.run(
                    instruction.format(query=query), url, task_family, {"query": query}, headless,
                ))
        return traces

    try:
        traces = asyncio.run(collect())
    except httpx.HTTPError as exc:
        console.print(f"ByteMart reset failed: {exc}", markup=False)
        raise typer.Exit(1) from exc
    table = Table(
        Column("Query", no_wrap=True), Column("Status", no_wrap=True),
        "Steps", "Tokens", Column("Trace ID", no_wrap=True), title=task_family,
    )
    for trace in traces:
        total_tokens = trace.total_prompt_tokens + trace.total_completion_tokens
        table.add_row(trace.task_params["query"], trace.status.value, str(len(trace.steps)),
                      str(total_tokens), trace.trace_id)
    console.print(table)
    failures = [trace for trace in traces if trace.status != TraceStatus.SUCCESS]
    for trace in failures:
        console.print(f"{trace.task_params['query']}: {trace.final_answer}", markup=False)
    if failures:
        raise typer.Exit(1)


@app.command()
def compile_family(
    task_family: Annotated[str, typer.Option()],
    min_traces: Annotated[int, typer.Option(min=2)] = 2,
) -> None:
    """Compile successful traces in a task family into a versioned plan."""
    try:
        plan = TraceGuard().compile_family(task_family, min_traces)
    except (CompilationError, PlanVersionConflictError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc

    console.print(f"Saved plan {plan.plan_id}", markup=False)
    stats = plan.stats
    table = Table("Compilation metric", "Value", title=Text(task_family))
    table.add_row("Source traces", str(stats.source_trace_count))
    table.add_row("Raw steps", str(stats.raw_steps_total))
    table.add_row("Pruned steps", str(stats.pruned_steps_total))
    table.add_row("Compiled steps", str(stats.compiled_step_count))
    table.add_row(
        "Lifted parameters",
        Text(", ".join(f"{{{{{parameter.name}}}}}" for parameter in plan.parameters) or "None"),
    )
    table.add_row("Semantic guards mined", str(stats.semantic_guards_mined))
    table.add_row("Dependency edges", str(len(plan.dependency_graph.edges)))
    console.print(table)


@app.command()
def list_plans(
    task_family: Annotated[str | None, typer.Option()] = None,
    limit: Annotated[int, typer.Option(min=1)] = 20,
) -> None:
    """List compiled plans, optionally filtered by task family."""
    table = Table(
        Column("Plan ID", no_wrap=True), Column("Task family", overflow="fold"),
        "Version", "Steps", "Semantic", "Traces", Column("Created at", overflow="fold"),
    )
    for row in PlanStore(Settings().data_dir).list_plans(task_family, limit):
        table.add_row(
            Text(row["plan_id"]), Text(row["task_family"]), str(row["version"]),
            str(row["step_count"]), str(row["semantic_guard_count"]),
            str(row["source_trace_count"]), Text(row["created_at"]),
        )
    console.print(table)


@app.command()
def inspect_plan(plan_id: str) -> None:
    """Show bindings, locators, guards, and data dependencies for a compiled plan."""
    try:
        plan = PlanStore(Settings().data_dir).load_plan(plan_id)
    except KeyError as exc:
        console.print(f"Plan not found: {plan_id}", markup=False)
        raise typer.Exit(1) from exc

    console.print(f"{plan.plan_id}  {plan.task_family}  version {plan.version}", markup=False)
    console.print(f"Start path {plan.start_url_path}", markup=False)
    parameters = Table("Name", "Type", "Observed values", "Used in steps", title="Parameters")
    for parameter in plan.parameters:
        parameters.add_row(
            Text(parameter.name), Text(parameter.param_type),
            Text(", ".join(parameter.observed_values)),
            ", ".join(str(index) for index in parameter.used_in_steps),
        )
    console.print(parameters)

    steps = Table(
        "Step", Column("Action", no_wrap=True), Column("Goal and value", overflow="fold"),
        Column("Side effect and approval", overflow="fold"),
        Column("Locators and guards", overflow="fold"), title="Compiled steps",
    )
    for step in plan.steps:
        details = []
        if step.polymorphic_locators:
            details.append("Top locators")
            for locator in step.polymorphic_locators[:2]:
                details.append(f"  {locator.rank}. {locator.strategy.value} {locator.expr}")
        for heading, guards in (
            ("Pre", step.pre_guards), ("Selection", step.selection_guards),
            ("Post", step.post_guards),
        ):
            if guards:
                details.append(f"{heading} guards")
                details.extend(
                    f"  {guard.guard_type.value} {json.dumps(guard.params, ensure_ascii=False)}"
                    for guard in guards
                )
        goal = step.semantic_goal
        if step.value_template is not None:
            goal += f"\nValue {step.value_template}"
        approval = "yes" if step.requires_human_approval else "no"
        steps.add_row(
            str(step.step_index), step.action_type.value, Text(goal),
            Text(f"{step.side_effect_level.value}\nHuman approval {approval}"),
            Text("\n".join(details)),
        )
    console.print(steps)

    edges = Table("Producer step", "Consumer step", "Artifact", "Type", title="Dependency graph")
    for edge in plan.dependency_graph.edges:
        edges.add_row(
            str(edge.producer_step), str(edge.consumer_step), Text(edge.artifact),
            Text(edge.dependency_type),
        )
    console.print(edges)


@app.command()
def list_traces(
    task_family: Annotated[str | None, typer.Option()] = None,
    limit: Annotated[int, typer.Option(min=1)] = 20,
) -> None:
    """List saved traces, optionally filtered by task family."""
    table = Table(Column("Trace ID", no_wrap=True), title=Text(task_family) if task_family else None)
    if task_family is None:
        table.add_column("Task family", overflow="fold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Steps")
    table.add_column("Tokens")
    store = TraceStore(Settings().data_dir)
    for row in store.list_traces(limit, task_family):
        family_cell = [Text(row["task_family"] or "")] if task_family is None else []
        table.add_row(
            Text(row["trace_id"]), *family_cell, row["status"], str(row["step_count"]),
            str(row["total_tokens"]),
        )
    console.print(table)


@app.command()
def inspect_trace(trace_id: str) -> None:
    """Show the actions, selected products, side effects, and numeric deltas."""
    try:
        trace = TraceStore(Settings().data_dir).load_trace(trace_id)
    except KeyError as exc:
        console.print(f"Trace not found: {trace_id}", markup=False)
        raise typer.Exit(1) from exc
    console.print(f"{trace.trace_id}  {trace.status.value}  {trace.instruction}", markup=False)
    table = Table(
        "Step", Column("Action", no_wrap=True), Column("Side effect", no_wrap=True),
        Column("Details", overflow="fold"),
    )
    for step in trace.steps:
        target = step.target_fingerprint
        target_label = f"{target.css_selector} ({target.role or target.tag})" if target else ""
        item = step.selected_item
        selected = f"{item.title} (${item.price:.2f})" if item and item.price is not None else (
            item.title if item else ""
        )
        url = step.before_url
        if step.dom_delta.url_changed:
            url += f" -> {step.after_url}"
        deltas = ", ".join(
            f"{name}: {change:+g}" for name, change in step.dom_delta.numeric_landmark_deltas.items()
        )
        details = []
        if target_label:
            details.append(f"Target {target_label}")
        if selected:
            details.append(f"Item {selected}")
        details.append(f"URL {url}")
        if deltas:
            details.append(f"Numeric deltas {deltas}")
        table.add_row(
            str(step.step_index), step.action.action_type.value, step.side_effect_level.value,
            Text("\n".join(details)),
        )
    console.print(table)


def _show_execution(result: ExecutionResult) -> None:
    console.print(Panel(Text(
        f"Run ID {result.run_id}\n"
        f"Plan {result.plan_id}\n"
        f"status={result.status.value}\n"
        f"llm_tokens_used={result.llm_tokens_used}\n"
        f"total_latency_ms={result.total_latency_ms:.2f}\n"
        f"Steps completed {result.steps_executed}/{result.steps_total}\n"
        f"Final URL {result.final_url}"
    ), title="Tier 2 execution"))
    table = Table(
        "Step", "Goal", "Locator strategy", "Guards (pre / selection / post)",
        "Selected item", "Result",
    )
    for step in result.steps:
        guards = " / ".join(
            "—" if guard is None else ("pass" if guard.passed else "fail")
            for guard in (step.pre_guard_result, step.selection_guard_result, step.post_guard_result)
        )
        item = step.selected_item
        selected = item.title if item else ""
        if item and item.price is not None:
            selected += f" (${item.price:.2f})"
        status = "success" if step.success else (
            "approval required" if step.approval_required and not step.approval_granted else "halted"
        )
        table.add_row(
            str(step.step_index), Text(step.semantic_goal),
            step.matched_locator_strategy.value if step.matched_locator_strategy else "—",
            guards, Text(selected), status,
        )
    if result.steps:
        console.print(table)

    if trigger := result.deopt_trigger:
        details = [
            f"Step {trigger.failed_step_index} • {trigger.failed_phase.value} • {trigger.reason.value}",
        ]
        if trigger.violations:
            details.extend(
                f"{v.guard_type.value} — {v.message} (expected {v.expected!r}, actual {v.actual!r})"
                for v in trigger.violations
            )
        elif trigger.error_message:
            details.append(trigger.error_message)
        details.append(f"Rollback window {trigger.recommended_rollback_window}")
        console.print(Panel(Text("\n".join(details)), title="Deoptimization required"))
    if request := result.pending_approval:
        details = [
            f"Step {request.step_index} • {request.side_effect_level.value}",
            request.semantic_goal, f"Target {request.target_text}", request.current_url,
            f"Parameters {json.dumps(request.bound_params, ensure_ascii=False)}",
            f"Numeric landmarks {json.dumps(request.numeric_landmarks, ensure_ascii=False)}",
        ]
        if result.steps[-1].error_message:
            details.append(result.steps[-1].error_message)
        console.print(Panel(Text("\n".join(details)), title="Human approval required"))
    for key in ("browser_error", "observation_error"):
        if key in result.metadata:
            console.print(Text(str(result.metadata[key])))


@app.command()
def run_tier2(
    url: Annotated[str, typer.Option()],
    plan_id: Annotated[str | None, typer.Option()] = None,
    task_family: Annotated[str | None, typer.Option()] = None,
    instruction: Annotated[str | None, typer.Option()] = None,
    param: Annotated[list[str] | None, typer.Option(help="Repeatable key=value parameter.")] = None,
    auto_approve_irreversible: Annotated[
        bool, typer.Option("--auto-approve-irreversible/--no-auto-approve-irreversible"),
    ] = False,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
) -> None:
    """Route and replay a compiled plan with deterministic guards."""
    if not (plan_id or task_family or instruction):
        raise typer.BadParameter("Supply --plan-id, --task-family, or --instruction.")
    params = _parse_params(param)
    data_dir = Settings().data_dir
    plans = PlanStore(data_dir)
    router = LocalIntentRouter(plans)
    try:
        if plan_id or task_family:
            plan, match = router.route_explicit(task_family or "", params, plan_id)
        else:
            routed = router.route_instruction(instruction or "", params)
            if routed is None:
                raise RoutingError("No compiled plan matched the instruction")
            plan, match = routed

        executor = Tier2Executor(Observer(data_dir), plans, ExecutionStore(data_dir))
        result = asyncio.run(executor.run(
            plan, url, match.extracted_params, headless,
            approval_callback=(lambda request: True) if auto_approve_irreversible else None,
        ))
    except RoutingError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc
    _show_execution(result)
    if result.status != ExecutionStatus.SUCCESS:
        raise typer.Exit(1)


@app.command()
def list_runs(
    task_family: Annotated[str | None, typer.Option()] = None,
    limit: Annotated[int, typer.Option(min=1)] = 20,
) -> None:
    """List saved Tier 2 runs, optionally filtered by task family."""
    table = Table(
        Column("Run ID", no_wrap=True), "Task family", "Status", "Steps",
        "LLM tokens", "Latency (ms)", "Deopt reason",
    )
    for row in ExecutionStore(Settings().data_dir).list_runs(task_family, limit):
        table.add_row(
            Text(row["run_id"]), Text(row["task_family"]), row["status"],
            f"{row['steps_executed']}/{row['steps_total']}", str(row["llm_tokens_used"]),
            f"{row['total_latency_ms']:.2f}", row["deopt_reason"] or "—",
        )
    console.print(table)


@app.command()
def inspect_run(run_id: str) -> None:
    """Show guard outcomes, selected items, and the handoff for one run."""
    try:
        result = ExecutionStore(Settings().data_dir).load_run(run_id)
    except KeyError as exc:
        console.print(f"Run not found: {run_id}", markup=False)
        raise typer.Exit(1) from exc
    _show_execution(result)


def _show_tiered_run(result: TieredRunResult) -> None:
    console.print(Panel(Text(
        f"Run ID {result.run_id}\n"
        f"execution_mode={result.execution_mode.name}\n"
        f"status={result.status.name}\n"
        f"total_llm_tokens={result.total_llm_tokens}\n"
        f"total_latency_ms={result.total_latency_ms:.2f}\n"
        f"tier2_latency_ms={result.tier2_latency_ms:.2f}  "
        f"deopt_latency_ms={result.deopt_latency_ms:.2f}\n"
        f"Native steps {result.tier2_steps_executed}\n"
        f"Learned blockers dismissed {result.transient_blockers_auto_dismissed}\n"
        f"plan_invalidated={str(result.plan_invalidated).lower()}"
    ), title="TraceGuard run"))
    if result.deopt_events:
        table = Table("Step", "Trigger", "Outcome", "Hot patch", "Resume", "LLM tokens")
        for event in result.deopt_events:
            table.add_row(
                str(event.trigger.failed_step_index), event.trigger.reason.value,
                event.outcome.value, Text(event.hot_patch.summary) if event.hot_patch else "",
                str(event.resumed_at_step_index) if event.resumed_at_step_index is not None else "—",
                str(event.deopt_prompt_tokens + event.deopt_completion_tokens),
            )
        console.print(table)
    if request := result.pending_approval:
        console.print(Panel(Text(
            f"Step {request.step_index} · {request.semantic_goal}\n"
            f"Target {request.target_text}\n{request.current_url}\n"
            f"Numeric landmarks {json.dumps(request.numeric_landmarks, ensure_ascii=False)}"
        ), title="Human approval required"))
    if result.fallback_trace_id:
        console.print(Text(f"Tier 0 trace {result.fallback_trace_id}"))
    if result.error_message:
        console.print(Text(result.error_message))


@app.command("run")
def run_unified(
    url: Annotated[str, typer.Option()],
    instruction: Annotated[str | None, typer.Option()] = None,
    task_family: Annotated[str | None, typer.Option()] = None,
    plan_id: Annotated[str | None, typer.Option()] = None,
    param: Annotated[list[str] | None, typer.Option(help="Repeatable key=value parameter.")] = None,
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    auto_approve_irreversible: Annotated[
        bool, typer.Option("--auto-approve-irreversible/--no-auto-approve-irreversible"),
    ] = False,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
    vcr_mode: VCRModeOption = CassetteMode.AUTO,
    vcr_dir: VCRDirectoryOption = None,
) -> None:
    """Run a compiled plan with local recovery and Tier 0 fallback."""
    if not (instruction or task_family or plan_id):
        raise typer.BadParameter("Supply --instruction, --task-family, or --plan-id.")
    params = _parse_params(param)
    settings = Settings()

    async def execute() -> TieredRunResult:
        directory = settings.data_dir
        async with _vlm_client(vlm_mode, settings, vcr_mode, vcr_dir) as client:
            runtime = TraceGuardRuntime(
                Observer(directory), client, TraceStore(directory), PlanStore(directory),
                ExecutionStore(directory), fallback_to_tier0_on_miss=True,
            )
            return await runtime.run(
                url, instruction, task_family, plan_id, params, headless,
                approval_callback=(lambda request: True) if auto_approve_irreversible else None,
            )

    try:
        result = asyncio.run(execute())
    except RoutingError as exc:
        console.print(Text(str(exc)))
        raise typer.Exit(1) from exc
    _show_tiered_run(result)
    if result.status != ExecutionStatus.SUCCESS:
        raise typer.Exit(1)
