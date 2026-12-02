import asyncio
import re
from dataclasses import dataclass, field
from time import perf_counter

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page

from traceguard.compiler.guard_evaluator import evaluate_selection_guards, select_matching_item
from traceguard.core.observer import ITEM_IDENTITY_JS
from traceguard.schemas.execution import DeoptReason, LocatorAttempt
from traceguard.schemas.plan import (
    CompiledStep,
    GuardEvalResult,
    LocatorStrategy,
    PolymorphicLocator,
)
from traceguard.schemas.telemetry import (
    ActionType,
    ElementFingerprint,
    PageSnapshot,
    StructuredItem,
)

_ARIA = re.compile(r"^role=([^\[]+)\[name='(.*)'\]$")
_CSS_ESCAPE = re.compile(r"\\(?:([0-9a-fA-F]{1,6})\s?|(.))")
_TAG_BY_ACTION = {
    ActionType.FILL: {"input", "textarea"},
    ActionType.SELECT_OPTION: {"select"},
    ActionType.CLICK: {"a", "button", "input"},
}
_TARGETLESS = {ActionType.SCROLL, ActionType.WAIT, ActionType.DONE, ActionType.FAIL}
_PRIORITY = {strategy: offset for offset, strategy in enumerate(LocatorStrategy)}

# Resolve identity by DOM node since different visible controls may have the same bounding box.
_IDENTIFY_TARGET = r"""
(el, candidates) => {
    /* ITEM_IDENTITY */
    const tag = el.localName;
    const control = ['input', 'textarea', 'select'].includes(tag);
    const text = control
        ? (el.type === 'password' ? '' : el.value) || el.placeholder || ''
        : el.innerText ?? el.textContent ?? '';
    const fields = {
        tag, text: Array.from(text.replace(/\s+/g, ' ').trim()).slice(0, 120).join(''),
        id_attr: el.getAttribute('id'), name_attr: el.getAttribute('name'),
        aria_label: el.getAttribute('aria-label'), data_testid: el.getAttribute('data-testid'),
        data_side_effect: el.getAttribute('data-side-effect'),
        input_type: tag === 'input' ? el.type : null, href: el.getAttribute('href'),
        parent_item_id: parentItemId(itemContainerFor(el)),
    };
    const index = candidates.findIndex(candidate =>
        Object.entries(fields).every(([key, value]) => candidate[key] === value) &&
        el.ownerDocument.querySelector(candidate.css_selector) === el);
    if (index >= 0) return {index};
    const parts = [];
    for (let node = el; node; node = node.parentElement) {
        let position = 1;
        for (let sibling = node.previousElementSibling; sibling;
             sibling = sibling.previousElementSibling) {
            if (sibling.localName === node.localName) position++;
        }
        parts.unshift(CSS.escape(node.localName) + ':nth-of-type(' + position + ')');
    }
    return {...fields, css_selector: parts.join(' > ')};
}
""".replace("/* ITEM_IDENTITY */", ITEM_IDENTITY_JS)
_IDENTITY_FIELDS = {
    "css_selector", "tag", "text", "id_attr", "name_attr", "aria_label", "data_testid",
    "data_side_effect", "input_type", "href", "parent_item_id",
}


def locate_on_page(page: Page, strategy: LocatorStrategy, expr: str) -> Locator:
    if strategy == LocatorStrategy.DATA_TESTID and "[data-testid" not in expr.casefold():
        # Phase 2 emits a bare test ID, while authored plans may use a CSS selector.
        return page.get_by_test_id(expr)
    if strategy == LocatorStrategy.ARIA_ROLE:
        match = _ARIA.fullmatch(expr)
        if match is None:
            raise ValueError(f"Invalid ARIA locator: {expr}")
        label = _CSS_ESCAPE.sub(
            lambda escape: chr(int(escape[1], 16)) if escape[1] else escape[2], match[2],
        )
        return page.get_by_role(match[1], name=label, exact=True)
    if strategy == LocatorStrategy.XPATH:
        return page.locator(f"xpath={expr}")
    return page.locator(expr)


@dataclass
class LocatorResolution:
    matched: bool
    fingerprint: ElementFingerprint | None = None
    selected_item: StructuredItem | None = None
    matched_locator: PolymorphicLocator | None = None
    attempts: list[LocatorAttempt] = field(default_factory=list)
    selection_guard_result: GuardEvalResult | None = None
    failure_reason: DeoptReason | None = None
    error_message: str = ""


def _item_for(
    fingerprint: ElementFingerprint, snapshot: PageSnapshot,
) -> StructuredItem | None:
    associated = [
        item for item in snapshot.structured_items if fingerprint.som_id in item.associated_som_ids
    ]
    if fingerprint.parent_item_id:
        exact = next((
            item for item in associated if item.item_id == fingerprint.parent_item_id
        ), None)
        if exact is not None:
            return exact
        candidate = next((
            item for item in snapshot.structured_items if item.item_id == fingerprint.parent_item_id
        ), None)
        if candidate is not None:
            return candidate
    return associated[0] if associated else None


class PolymorphicLocatorResolver:
    def __init__(self, per_locator_timeout_ms: int = 400) -> None:
        self.per_locator_timeout_ms = per_locator_timeout_ms

    async def resolve(
        self, page: Page, step: CompiledStep, before_snapshot: PageSnapshot,
        bound_params: dict[str, str],
    ) -> LocatorResolution:
        attempts: list[LocatorAttempt] = []
        if not step.polymorphic_locators and step.action_type in _TARGETLESS:
            guards = evaluate_selection_guards(
                step.selection_guards, before_snapshot, None, bound_params,
            )
            return self._checked(guards, attempts)

        for loc in sorted(step.polymorphic_locators, key=lambda entry: entry.rank):
            started = perf_counter()
            item = guards = fingerprint = None
            error = None
            try:
                async with asyncio.timeout(self.per_locator_timeout_ms / 1000):
                    if loc.strategy == LocatorStrategy.ITEM_SEMANTIC_MATCH:
                        item, guards = select_matching_item(
                            step.selection_guards, before_snapshot, bound_params,
                        )
                        if item is not None:
                            fingerprint = await self._item_target(page, before_snapshot, item, loc)
                        else:
                            error = "No candidate item passed the selection guards"
                    else:
                        target = self._locator(page, step, before_snapshot, loc)
                        if target is not None:
                            fingerprint = await self.live_fingerprint(target, before_snapshot)
            except (PlaywrightError, TimeoutError, ValueError) as exc:
                error = str(exc).splitlines()[0] if str(exc) else "Locator timed out"

            attempts.append(LocatorAttempt(
                rank=loc.rank, strategy=loc.strategy, expr=loc.expr,
                matched=fingerprint is not None, latency_ms=(perf_counter() - started) * 1000,
                error=error if fingerprint is not None else error or "No visible, enabled target",
            ))
            if guards is not None and not guards.passed:
                return self._checked(guards, attempts)
            if fingerprint is None:
                continue
            if guards is None:
                item = _item_for(fingerprint, before_snapshot)
                guards = evaluate_selection_guards(
                    step.selection_guards, before_snapshot, item, bound_params,
                )
            return self._checked(guards, attempts, fingerprint, item, loc)

        return LocatorResolution(
            matched=False, attempts=attempts, failure_reason=DeoptReason.LOCATOR_NOT_FOUND,
            error_message=f"No locator found a visible, enabled target for {step.semantic_goal!r}",
        )

    @staticmethod
    def _checked(
        guards: GuardEvalResult, attempts: list[LocatorAttempt],
        fingerprint: ElementFingerprint | None = None, item: StructuredItem | None = None,
        locator: PolymorphicLocator | None = None,
    ) -> LocatorResolution:
        return LocatorResolution(
            matched=guards.passed, fingerprint=fingerprint, selected_item=item,
            matched_locator=locator, attempts=attempts, selection_guard_result=guards,
            failure_reason=None if guards.passed else DeoptReason.SELECTION_GUARD_VIOLATION,
            error_message="" if guards.passed else "No target passed the selection guards",
        )

    async def _item_target(
        self, page: Page, snapshot: PageSnapshot, item: StructuredItem, loc: PolymorphicLocator,
    ) -> ElementFingerprint | None:
        hint = (loc.action_text_hint or "").strip().casefold()
        elements = [
            fp for fp in snapshot.interactive_elements
            if fp.som_id in item.associated_som_ids and fp.is_visible and fp.is_enabled
            and fp.bbox.width > 0 and fp.bbox.height > 0
        ]
        target = next((fp for fp in elements if hint and fp.text.strip().casefold() == hint), None)
        if target is None:
            target = next((fp for fp in elements if fp.tag in {"a", "button"}), None)
        if target is None or not target.css_selector:
            return None
        live = await self.live_fingerprint(page.locator(target.css_selector), snapshot)
        return target if live == target else None

    @staticmethod
    def _locator(
        page: Page, step: CompiledStep, snapshot: PageSnapshot, loc: PolymorphicLocator,
    ) -> Locator | None:
        if loc.strategy != LocatorStrategy.RELATIVE_ANCHOR:
            return locate_on_page(page, loc.strategy, loc.expr)
        relation, separator, text = loc.expr.partition(":")
        if not separator:
            raise ValueError(f"Invalid relative anchor: {loc.expr}")
        tags = _TAG_BY_ACTION.get(step.action_type)
        element = next((
            fp for fp in snapshot.interactive_elements
            if fp.is_visible and fp.is_enabled and (tags is None or fp.tag in tags)
            and any(anchor.relation == relation
                    and anchor.anchor_text.strip().casefold() == text.strip().casefold()
                    for anchor in fp.relative_anchors)
        ), None)
        return page.locator(element.css_selector) if element else None

    async def live_fingerprint(
        self, target: Locator, snapshot: PageSnapshot,
    ) -> ElementFingerprint | None:
        target = target.first
        timeout = self.per_locator_timeout_ms
        await target.wait_for(state="visible", timeout=timeout)
        if not await target.is_enabled(timeout=timeout):
            return None
        elements = snapshot.interactive_elements
        identity = await target.evaluate(
            _IDENTIFY_TARGET,
            [fp.model_dump(include=_IDENTITY_FIELDS) for fp in elements],
            timeout=timeout,
        )
        if "index" in identity:
            fp = elements[identity["index"]]
            return fp if fp.is_enabled else None
        bbox = await target.bounding_box(timeout=timeout)
        if bbox is None:
            return None
        return ElementFingerprint(som_id=0, xpath="", bbox=bbox, **identity)


def update_locator_cache(step: CompiledStep, attempts: list[LocatorAttempt]) -> bool:
    locators = {(loc.strategy, loc.expr): loc for loc in step.polymorphic_locators}
    changed = False
    for attempt in attempts:
        loc = locators.get((attempt.strategy, attempt.expr))
        if loc is not None:
            if attempt.matched:
                loc.hit_count += 1
            else:
                loc.fail_count += 1
            changed = True

    ranked = sorted(step.polymorphic_locators, key=lambda loc: (
        loc.strategy != LocatorStrategy.ITEM_SEMANTIC_MATCH,
        -(loc.hit_count + 1) / (loc.hit_count + loc.fail_count + 2),
        _PRIORITY[loc.strategy],
        loc.rank,
    ))
    changed |= ranked != step.polymorphic_locators
    for rank, loc in enumerate(ranked, start=1):
        if loc.rank != rank:
            loc.rank = rank
            changed = True
    step.polymorphic_locators = ranked
    return changed
