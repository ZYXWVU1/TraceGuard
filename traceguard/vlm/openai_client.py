import asyncio
import base64
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import ValidationError

from traceguard.config import Settings
from traceguard.schemas.telemetry import ActionType, AgentAction, PageSnapshot, TraceStep

from .base import BaseVLMClient, VLMResponse
from .prompts import RETRY_PROMPT, SYSTEM_PROMPT, build_prompt

_TARGETED_ACTIONS = {ActionType.CLICK, ActionType.FILL, ActionType.SELECT_OPTION}


class _InvalidSomId(ValueError):
    def __init__(self, som_id: int | None) -> None:
        super().__init__("Out-of-range som_id")
        self.som_id = som_id


def parse_vlm_action_json(raw_text: str, valid_som_ids: set[int]) -> AgentAction:
    """Extract the action object from prose or fences and validate its target."""
    decoder = json.JSONDecoder()
    start = raw_text.find("{")
    while start != -1:
        try:
            _, end = decoder.raw_decode(raw_text, start)
        except (json.JSONDecodeError, RecursionError):
            start = raw_text.find("{", start + 1)
            continue
        try:
            action = AgentAction.model_validate_json(raw_text[start:end], strict=True)
        except ValidationError:
            start = raw_text.find("{", end)
            continue
        if action.action_type in _TARGETED_ACTIONS and action.target_som_id not in valid_som_ids:
            raise _InvalidSomId(action.target_som_id)
        return action
    raise ValueError("Model returned invalid action JSON")


class OpenAICompatibleVLMClient(BaseVLMClient):
    def __init__(self, settings: Settings | None = None) -> None:
        config = settings if settings is not None else Settings()
        key = config.vlm_api_key.get_secret_value() if config.vlm_api_key else ""
        self._client = AsyncOpenAI(
            api_key=key or "local", base_url=config.vlm_base_url,
            timeout=config.vlm_timeout_s, max_retries=0,
        )
        self.model = config.vlm_model
        self.backend_name = f"openai:{self.model}"

    async def aclose(self) -> None:
        await self._client.close()

    async def decide_next_action(
        self, instruction: str, snapshot: PageSnapshot, history: Sequence[TraceStep],
        *, task_family: str | None = None, task_params: Mapping[str, str] | None = None,
        som_image_bytes: bytes | None = None,
    ) -> VLMResponse:
        started = perf_counter()
        raw_image = som_image_bytes
        if raw_image is None:
            if snapshot.som_screenshot_path is None:
                raise ValueError("A Set-of-Mark screenshot is required by the vision model")
            raw_image = await asyncio.to_thread(Path(snapshot.som_screenshot_path).read_bytes)
        image_url = "data:image/png;base64," + base64.b64encode(raw_image).decode("ascii")
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": build_prompt(
                    instruction, snapshot, history, task_family, task_params
                )},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]},
        ]
        prompt_tokens = completion_tokens = 0
        raw_text = ""
        action = AgentAction(action_type=ActionType.FAIL, reasoning="Model returned invalid JSON")
        valid_som_ids = {fp.som_id for fp in snapshot.interactive_elements}
        for attempt in range(2):
            response = await self._client.chat.completions.create(model=self.model, messages=messages)
            if response.usage:
                prompt_tokens += response.usage.prompt_tokens
                completion_tokens += response.usage.completion_tokens
            raw_text = (response.choices[0].message.content or "") if response.choices else ""
            try:
                action = parse_vlm_action_json(raw_text, valid_som_ids)
            except ValueError as exc:
                action = AgentAction(action_type=ActionType.FAIL, reasoning=str(exc))
                if attempt == 0:
                    hint = RETRY_PROMPT
                    if isinstance(exc, _InvalidSomId):
                        hint += (
                            f" som_id {exc.som_id} does not exist; "
                            f"choose from valid IDs {sorted(valid_som_ids)}."
                        )
                    messages[0] = {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{hint}"}
            else:
                break
        return VLMResponse(action, prompt_tokens, completion_tokens,
                           (perf_counter() - started) * 1000, raw_text)
