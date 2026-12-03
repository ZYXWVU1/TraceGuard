from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from inspect import Parameter, signature

from traceguard.schemas.deopt import DeoptStepLog
from traceguard.schemas.execution import DeoptTrigger
from traceguard.schemas.plan import CompiledStep
from traceguard.schemas.telemetry import AgentAction, PageSnapshot, TraceStep

from .pricing import estimate_cost_usd
from .prompts import build_deopt_instruction


@dataclass(frozen=True)
class VLMResponse:
    action: AgentAction
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    raw_text: str
    replayed: bool = field(default=False, compare=False, repr=False)


class BaseVLMClient(ABC):
    backend_name: str = "custom"

    def response_cost_usd(self, response: VLMResponse) -> float:
        if response.replayed:
            return 0.0
        return estimate_cost_usd(self.backend_name, response.prompt_tokens, response.completion_tokens)

    @abstractmethod
    async def decide_next_action(
        self, instruction: str, snapshot: PageSnapshot, history: Sequence[TraceStep],
        *, task_family: str | None = None, task_params: Mapping[str, str] | None = None,
    ) -> VLMResponse:
        """Decide one action using the current snapshot and completed steps."""

    async def decide_deopt_action(
        self,
        trigger: DeoptTrigger,
        step: CompiledStep,
        rendered_value: str | None,
        bound_params: dict[str, str],
        snapshot: PageSnapshot,
        deopt_history: list[DeoptStepLog],
        remaining_budget: int,
        som_image_bytes: bytes | None = None,
    ) -> VLMResponse:
        instruction = build_deopt_instruction(
            trigger, step, rendered_value, bound_params, remaining_budget,
        )
        if deopt_history:
            instruction += "\nPrevious recovery attempts\n" + "\n".join(
                f"{log.action.action_type.value} {log.target_text!r}: "
                f"{log.error_message or 'completed'}" for log in deopt_history
            )
        method = self.decide_next_action
        parameters = signature(method).parameters
        if "som_image_bytes" in parameters or any(
            parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
        ):
            return await method(
                instruction=instruction, snapshot=snapshot, history=[],
                som_image_bytes=som_image_bytes,
            )
        # Older adapters use the image path in the snapshot.
        return await method(instruction=instruction, snapshot=snapshot, history=[])
