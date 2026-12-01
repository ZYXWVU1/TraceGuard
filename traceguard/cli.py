import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import Enum
from typing import Annotated
from urllib.parse import urljoin

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.table import Column, Table
from rich.text import Text

from traceguard.config import Settings
from traceguard.core.interpreter import Tier0Interpreter
from traceguard.core.observer import Observer
from traceguard.schemas.telemetry import RawTrace, TraceStatus
from traceguard.storage.trace_store import TraceStore
from traceguard.vlm.mock_client import ScriptedMockVLMClient
from traceguard.vlm.openai_client import OpenAICompatibleVLMClient

app = typer.Typer(help="Run and inspect TraceGuard browser traces.", no_args_is_help=True)
console = Console()
_INSTRUCTIONS = {
    "add_cheapest_to_cart": "Add the cheapest {query} to the cart.",
    "checkout_cheapest_item": "Check out with the cheapest {query}.",
}


class VLMMode(str, Enum):
    MOCK = "mock"
    OPENAI = "openai"


@asynccontextmanager
async def _interpreter(mode: VLMMode) -> AsyncIterator[Tier0Interpreter]:
    settings = Settings()
    client = (ScriptedMockVLMClient() if mode == VLMMode.MOCK
              else OpenAICompatibleVLMClient(settings))
    try:
        yield Tier0Interpreter(
            Observer(settings.data_dir), client, TraceStore(settings.data_dir),
            settings.max_steps, navigation_timeout_ms=settings.navigation_timeout_ms,
        )
    finally:
        if isinstance(client, OpenAICompatibleVLMClient):
            await client.aclose()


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
def run_tier0(
    url: Annotated[str, typer.Option()],
    instruction: Annotated[str, typer.Option()],
    task_family: Annotated[str | None, typer.Option()] = None,
    param: Annotated[list[str] | None, typer.Option(help="Repeatable key=value parameter.")] = None,
    vlm_mode: Annotated[VLMMode, typer.Option()] = VLMMode.MOCK,
    headless: Annotated[bool, typer.Option("--headless/--headed")] = True,
) -> None:
    """Run one exploratory Tier 0 trace."""
    params = _parse_params(param)

    async def run() -> RawTrace:
        async with _interpreter(vlm_mode) as interpreter:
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
) -> None:
    """Reset ByteMart and collect separate keyboard, mouse, and monitor traces."""
    instruction = _INSTRUCTIONS.get(task_family)
    if instruction is None:
        raise typer.BadParameter(f"Choose one of {', '.join(_INSTRUCTIONS)}",
                                 param_hint="--task-family")

    async def collect() -> list[RawTrace]:
        traces = []
        async with _interpreter(vlm_mode) as interpreter, httpx.AsyncClient(timeout=10) as http:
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
