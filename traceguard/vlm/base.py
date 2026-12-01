from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from traceguard.schemas.telemetry import AgentAction, PageSnapshot, TraceStep


@dataclass(frozen=True)
class VLMResponse:
    action: AgentAction
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    raw_text: str


class BaseVLMClient(ABC):
    backend_name: str = "custom"

    @abstractmethod
    async def decide_next_action(
        self, instruction: str, snapshot: PageSnapshot, history: Sequence[TraceStep],
        *, task_family: str | None = None, task_params: Mapping[str, str] | None = None,
    ) -> VLMResponse:
        """Decide one action using the current snapshot and completed steps."""
