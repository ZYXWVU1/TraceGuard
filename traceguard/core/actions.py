import asyncio
import math
from contextlib import suppress

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Frame, Page, Request
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from traceguard.core.settler import wait_for_dom_quiescence
from traceguard.schemas.telemetry import (
    ActionType,
    AgentAction,
    ElementFingerprint,
    SideEffectLevel,
)

_IRREVERSIBLE_WORDS = (
    "place order", "confirm order", "pay now", "purchase", "delete",
    "remove account", "submit payment",
)
_REVERSIBLE_WORDS = ("add to cart", "add to basket", "remove", "update", "save", "checkout")
_EXPLICIT_LEVELS = {level.value: level for level in SideEffectLevel}
_READ_ONLY_ACTIONS = {ActionType.SCROLL, ActionType.WAIT, ActionType.DONE, ActionType.FAIL}
_TARGETED_ACTIONS = {ActionType.CLICK, ActionType.FILL, ActionType.SELECT_OPTION}
_VALUE_ACTIONS = {ActionType.FILL, ActionType.SELECT_OPTION, ActionType.PRESS_KEY}
_TIMEOUT_MS = 5000


def classify_side_effect(action: AgentAction, fp: ElementFingerprint | None) -> SideEffectLevel:
    if fp is not None and fp.data_side_effect in _EXPLICIT_LEVELS:
        return _EXPLICIT_LEVELS[fp.data_side_effect]
    if fp is None or action.action_type in _READ_ONLY_ACTIONS:
        return SideEffectLevel.READ_ONLY
    identity = (fp.id_attr or "").lower(), (fp.name_attr or "").lower()
    labels = (fp.text, fp.aria_label or "", *identity)
    text = " ".join(labels).lower().replace("-", " ").replace("_", " ")
    if any(word in text for word in _IRREVERSIBLE_WORDS):
        return SideEffectLevel.IRREVERSIBLE_COMMIT
    if any(word in text for word in _REVERSIBLE_WORDS):
        return SideEffectLevel.REVERSIBLE_WRITE
    if action.action_type == ActionType.FILL and not any(
        "search" in field or "q" in field for field in identity
    ):
        return SideEffectLevel.REVERSIBLE_WRITE
    return SideEffectLevel.READ_ONLY


async def execute_action(
    page: Page, action: AgentAction, fp: ElementFingerprint | None, *,
    strict_target: bool = False, timeout_ms: int = _TIMEOUT_MS,
    settle_delay_s: float = 0.15,
) -> None:
    kind, value = action.action_type, action.value
    if kind in {ActionType.DONE, ActionType.FAIL}:
        return
    if kind in _TARGETED_ACTIONS and fp is None:
        raise ValueError(f"{kind.value} requires a visible target")
    if kind in _VALUE_ACTIONS and value is None:
        raise ValueError(f"{kind.value} requires a value")

    navigated = navigation_requested = False

    def notice_navigation(frame: Frame) -> None:
        nonlocal navigated
        if frame == page.main_frame:
            navigated = True

    def notice_request(request: Request) -> None:
        nonlocal navigation_requested
        if request.is_navigation_request():
            with suppress(PlaywrightError):
                if request.frame == page.main_frame:
                    navigation_requested = True

    page.on("framenavigated", notice_navigation)
    page.on("request", notice_request)
    try:
        if fp is not None:
            if not fp.is_enabled:
                raise ValueError(f"Target {fp.som_id} is disabled")
            target = page.locator(fp.css_selector).first
            cx = fp.bbox.x + fp.bbox.width / 2
            cy = fp.bbox.y + fp.bbox.height / 2

        if kind == ActionType.CLICK:
            try:
                await target.click(timeout=timeout_ms)
            except PlaywrightTimeoutError:
                # The click may have submitted a form while the response is still pending.
                if strict_target or (navigation_requested and not navigated):
                    raise
                if not navigated:
                    await page.mouse.click(cx, cy)
        elif kind == ActionType.FILL:
            try:
                await target.fill(value, timeout=timeout_ms)
            except PlaywrightError:
                if strict_target:
                    raise
                await page.mouse.click(cx, cy)
                await page.keyboard.press("ControlOrMeta+A")
                if value:
                    await page.keyboard.type(value)
                else:
                    await page.keyboard.press("Backspace")
        elif kind == ActionType.SELECT_OPTION:
            try:
                await target.select_option(label=value, timeout=timeout_ms)
            except PlaywrightTimeoutError:
                await target.select_option(value=value, timeout=timeout_ms)
        elif kind == ActionType.PRESS_KEY:
            if fp is not None:
                await target.focus(timeout=timeout_ms)
            await page.keyboard.press(value)
        elif kind == ActionType.SCROLL:
            direction = (value or "down").lower()
            if direction not in {"up", "down"}:
                raise ValueError("Scroll direction must be up or down")
            await page.mouse.wheel(0, -600 if direction == "up" else 600)
        elif kind == ActionType.WAIT:
            seconds = float(value or 1.0)
            if not math.isfinite(seconds):
                raise ValueError("Wait duration must be finite")
            await asyncio.sleep(min(max(seconds, 0.0), 5.0))

        if kind in _TARGETED_ACTIONS or kind == ActionType.PRESS_KEY:
            await wait_for_dom_quiescence(page, quiet_window_ms=min(120, round(settle_delay_s * 1000)))
        elif settle_delay_s:
            await asyncio.sleep(settle_delay_s)
    finally:
        page.remove_listener("framenavigated", notice_navigation)
        page.remove_listener("request", notice_request)
