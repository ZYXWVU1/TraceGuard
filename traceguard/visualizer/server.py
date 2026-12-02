import asyncio
from collections import deque
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from traceguard.benchmark.baselines import Emit
from traceguard.benchmark.runner import QUERIES, TASK_FAMILY, BenchmarkRunner
from traceguard.chaos import CHAOS_PRESETS, ChaosType
from traceguard.schemas.benchmark import BaselineName, TrialRecord
from traceguard.schemas.plan import CompiledPlan
from traceguard.vlm.base import BaseVLMClient
from traceguard.vlm.mock_client import ScriptedMockVLMClient

_DASHBOARD = Path(__file__).parent / "templates" / "dashboard.html"


class Bootstrap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cmd: Literal["bootstrap"]


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cmd: Literal["run_comparison"]
    query: Literal["audio", "keyboard", "mouse", "monitor"]
    chaos_type: ChaosType = ChaosType.NONE
    baseline: BaselineName = BaselineName.TRACEGUARD_2_0


_COMMAND = TypeAdapter(Annotated[Bootstrap | Comparison, Field(discriminator="cmd")])


def _plan_metadata(plan: CompiledPlan | None) -> dict | None:
    if plan is None:
        return None
    return {"plan_id": plan.plan_id, "version": plan.version, "task_family": plan.task_family,
            "steps": len(plan.steps), "guards": plan.stats.total_guards_mined,
            "training_traces": len(plan.source_trace_ids)}


def create_app(
    shop_url: str = "http://127.0.0.1:8000", vlm_client: BaseVLMClient | None = None,
    data_dir: Path | str = ".traceguard_data/demo",
) -> FastAPI:
    app = FastAPI(title="TraceGuard Live Demo")
    runner = BenchmarkRunner(shop_url, vlm_client or ScriptedMockVLMClient(), data_dir)
    shop_lock = asyncio.Lock()
    latest: deque[TrialRecord] = deque(maxlen=30)

    @app.get("/", include_in_schema=False)
    async def dashboard():
        return FileResponse(_DASHBOARD, media_type="text/html")

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "shop_url": runner.shop_base_url}

    @app.get("/api/status")
    async def status():
        return {
            "plan": _plan_metadata(runner.plan_store.load_latest_plan(TASK_FAMILY)),
            "latest_runs": [trial.model_dump(mode="json") for trial in latest],
            "chaos_presets": [preset.model_dump(mode="json") for preset in CHAOS_PRESETS.values()],
            "queries": QUERIES,
        }

    async def dispatch(command: Bootstrap | Comparison, emit: Emit) -> None:
        async with shop_lock:
            plan = runner.plan_store.load_latest_plan(TASK_FAMILY)
            if plan is None:
                await emit({"event": "bootstrap_started", "phase_badge": "TIER 0 VLM"})
                async with runner.browser() as browser:
                    plan = await runner.prepare(browser, emit=emit)
            if isinstance(command, Bootstrap):
                await runner.reset()
            await emit({"event": "bootstrap_complete", "plan": _plan_metadata(plan),
                        "phase_badge": "PLAN COMPILED"})
            if isinstance(command, Bootstrap):
                return
            await emit({"event": "run_started", "baseline": command.baseline,
                        "query": command.query, "chaos_type": command.chaos_type,
                        "latency_ms": 0, "llm_tokens": 0})
            async with runner.browser() as browser:
                trial, mode = await runner.run_trial(
                    browser, plan, command.query, command.baseline,
                    (CHAOS_PRESETS[command.chaos_type],), emit=emit,
                )
            latest.appendleft(trial)
            await emit({"event": "run_complete", **trial.model_dump(mode="json"),
                        "execution_mode": mode, "ground_truth_cart": trial.actual_cart_item_ids})

    @app.websocket("/ws/demo")
    async def websocket(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"event": "connected", "shop_url": runner.shop_base_url})
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    command = _COMMAND.validate_json(raw)
                    await dispatch(command, ws.send_json)
                except ValidationError as exc:
                    await ws.send_json({"event": "error", "message": exc.errors()[0]["msg"]})
                except WebSocketDisconnect:
                    raise
                except Exception as exc:
                    await ws.send_json({"event": "error", "message": str(exc)})
        except WebSocketDisconnect:
            return

    return app
