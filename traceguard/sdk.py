from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from traceguard.compiler import MultiTraceCompiler
from traceguard.config import Settings
from traceguard.core.observer import Observer
from traceguard.runtime.exceptions import PlanNotFoundError
from traceguard.runtime.executor import ApprovalCallback
from traceguard.runtime.orchestrator import TraceGuardRuntime
from traceguard.schemas.deopt import TieredRunResult
from traceguard.schemas.plan import CompiledPlan
from traceguard.storage.execution_store import ExecutionStore
from traceguard.storage.plan_store import PlanStore, PlanVersionConflictError
from traceguard.storage.trace_store import TraceStore
from traceguard.vlm.base import BaseVLMClient
from traceguard.vlm.mock_client import ScriptedMockVLMClient
from traceguard.vlm.openai_client import OpenAICompatibleVLMClient
from traceguard.vlm.vcr_client import VCRMode, VCRVLMClient


@asynccontextmanager
async def open_vlm_client(
    mode: str, settings: Settings, cassette: Path | None = None, vcr_mode: VCRMode = "auto",
) -> AsyncIterator[BaseVLMClient]:
    if mode not in {"mock", "openai"}:
        raise ValueError(f"Unknown VLM mode: {mode!r}")
    if vcr_mode not in {"auto", "record", "replay"}:
        raise ValueError(f"Unknown VCR mode: {vcr_mode!r}")
    if vcr_mode != "auto" and cassette is None:
        raise ValueError("A cassette path is required for VCR record or replay")
    if vcr_mode == "replay":
        yield VCRVLMClient(None, cassette, vcr_mode)
        return
    client = ScriptedMockVLMClient() if mode == "mock" else OpenAICompatibleVLMClient(settings)
    try:
        yield VCRVLMClient(client, cassette, vcr_mode) if cassette is not None else client
    finally:
        if isinstance(client, OpenAICompatibleVLMClient):
            await client.aclose()


class TraceGuard:
    """Compile, inspect and run locally stored TraceGuard plans."""

    def __init__(
        self, data_dir: Path | None = None, vlm_mode: str = "mock", headless: bool = True,
        vcr_cassette: Path | None = None, vcr_mode: VCRMode = "auto",
    ) -> None:
        self.settings = Settings() if data_dir is None else Settings(data_dir=data_dir)
        self.data_dir = self.settings.data_dir
        self.vlm_mode = vlm_mode
        self.headless = headless
        self.vcr_cassette = vcr_cassette
        self.vcr_mode = vcr_mode
        self.plan_store = PlanStore(self.data_dir)
        self.trace_store = TraceStore(self.data_dir)

    def list_plans(self, task_family: str | None = None) -> list[dict]:
        records = []
        for row in self.plan_store.list_plans(task_family, limit=-1):
            plan = self.plan_store.load_plan(row["plan_id"])
            branches = [branch for step in plan.steps for branch in step.branches]
            guard_count = sum(len(step.pre_guards) + len(step.selection_guards)
                              + len(step.post_guards) for step in plan.steps)
            guard_count += sum(len(step.selection_guards) + len(step.post_guards)
                               for branch in branches for step in branch.branch_steps)
            records.append({
                **{key: value for key, value in row.items() if key != "json_path"},
                "parameters": [param.model_dump(mode="json") for param in plan.parameters],
                "guard_count": guard_count, "branch_count": len(branches),
                "is_invalidated": plan.is_invalidated,
            })
        return records

    def inspect_plan(
        self, plan_id: str | None = None, task_family: str | None = None,
    ) -> CompiledPlan:
        if (plan_id is None) == (task_family is None):
            raise ValueError("Supply exactly one of plan_id or task_family")
        if plan_id is not None:
            return self.plan_store.load_plan(plan_id)
        plan = self.plan_store.load_latest_plan(task_family, include_invalidated=True)
        if plan is None:
            raise PlanNotFoundError(f"No compiled plan for {task_family!r}")
        return plan

    def compile_family(self, task_family: str, min_traces: int = 2) -> CompiledPlan:
        compiler = MultiTraceCompiler(min_traces)
        traces = self.trace_store.load_traces_by_family(task_family)
        for attempt in range(3):
            plan = compiler.compile(task_family, traces, self.plan_store.next_version(task_family))
            try:
                self.plan_store.save_plan(plan)
            except PlanVersionConflictError:
                if attempt == 2:
                    raise
            else:
                return plan

    async def run(
        self, start_url: str, instruction: str | None = None, task_family: str | None = None,
        params: dict[str, str] | None = None, approval_callback: ApprovalCallback | None = None,
    ) -> TieredRunResult:
        async with open_vlm_client(
            self.vlm_mode, self.settings, self.vcr_cassette, self.vcr_mode,
        ) as client:
            runtime = TraceGuardRuntime(
                Observer(self.data_dir), client, self.trace_store, self.plan_store,
                ExecutionStore(self.data_dir),
            )
            return await runtime.run(
                start_url, instruction, task_family, params=params, headless=self.headless,
                approval_callback=approval_callback,
            )
