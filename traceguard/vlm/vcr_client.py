import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit

from traceguard.schemas.deopt import DeoptStepLog
from traceguard.schemas.execution import DeoptTrigger
from traceguard.schemas.plan import CompiledStep
from traceguard.schemas.telemetry import AgentAction, PageSnapshot, TraceStep

from .base import BaseVLMClient, VLMResponse
from .prompts import build_deopt_instruction

VCRMode = Literal["record", "replay", "auto"]
_CASSETTE_WRITE_LOCK = Lock()


class VCRVLMClient(BaseVLMClient):
    """Record responses and their original metrics for offline replay."""

    def __init__(
        self, inner_client: BaseVLMClient | None, cassette_path: Path, mode: VCRMode = "auto",
    ) -> None:
        if mode not in {"record", "replay", "auto"}:
            raise ValueError(f"Unknown VCR mode: {mode!r}")
        if mode == "record" and inner_client is None:
            raise ValueError("VCR record mode requires an inner VLM client")
        self.inner_client = inner_client
        self.cassette_path = Path(cassette_path)
        self.mode = mode
        self.backend_name = inner_client.backend_name if inner_client else "local:vcr"
        self._request_lock = asyncio.Lock()

    def _read(self) -> dict:
        try:
            return json.loads(self.cassette_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _write(self, key: str, response: VLMResponse) -> None:
        with _CASSETTE_WRITE_LOCK:
            cassette = self._read()
            cassette[key] = {
                "action": response.action.model_dump(mode="json"),
                "prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens,
                "latency_ms": response.latency_ms, "raw_text": response.raw_text,
            }
            self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.cassette_path.parent, delete=False) as file:
                pending = Path(file.name)
            try:
                pending.write_text(json.dumps(cassette, indent=2, ensure_ascii=False), encoding="utf-8")
                pending.replace(self.cassette_path)
            finally:
                pending.unlink(missing_ok=True)

    async def _response(
        self, method_name: str, instruction: str, snapshot: PageSnapshot, history_length: int,
        call: Callable[[BaseVLMClient], Awaitable[VLMResponse]],
    ) -> VLMResponse:
        fingerprint = json.dumps([
            method_name, instruction, urlsplit(snapshot.url).path or "/", snapshot.dom_hash,
            history_length,
        ], ensure_ascii=False, separators=(",", ":"))
        key = sha256(fingerprint.encode("utf-8")).hexdigest()
        async with self._request_lock:
            if self.mode != "record" and (entry := self._read().get(key)) is not None:
                return VLMResponse(
                    AgentAction.model_validate(entry["action"]), entry["prompt_tokens"],
                    entry["completion_tokens"], entry["latency_ms"], entry["raw_text"],
                    replayed=True,
                )
            if self.mode == "replay" or self.inner_client is None:
                raise KeyError(f"VCR cassette miss for {method_name}: {key}")
            response = await call(self.inner_client)
            self._write(key, response)
            return response

    async def decide_next_action(
        self, instruction: str, snapshot: PageSnapshot, history: Sequence[TraceStep],
        *, task_family: str | None = None, task_params: Mapping[str, str] | None = None,
    ) -> VLMResponse:
        return await self._response(
            "decide_next_action", instruction, snapshot, len(history),
            lambda client: client.decide_next_action(
                instruction, snapshot, history, task_family=task_family, task_params=task_params,
            ),
        )

    async def decide_deopt_action(
        self, trigger: DeoptTrigger, step: CompiledStep, rendered_value: str | None,
        bound_params: dict[str, str], snapshot: PageSnapshot, deopt_history: list[DeoptStepLog],
        remaining_budget: int, som_image_bytes: bytes | None = None,
    ) -> VLMResponse:
        instruction = build_deopt_instruction(trigger, step, rendered_value, bound_params, remaining_budget)
        return await self._response(
            "decide_deopt_action", instruction, snapshot, len(deopt_history),
            lambda client: client.decide_deopt_action(
                trigger, step, rendered_value, bound_params, snapshot, deopt_history,
                remaining_budget, som_image_bytes=som_image_bytes,
            ),
        )
