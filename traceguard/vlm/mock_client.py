import re
from collections.abc import Mapping, Sequence
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

from traceguard.compiler.guard_evaluator import select_matching_item
from traceguard.runtime.branching import is_branch_navigation
from traceguard.runtime.hot_patcher import is_blocker_dismiss_element, is_dismiss_control
from traceguard.schemas.deopt import DeoptStepLog
from traceguard.schemas.execution import DeoptTrigger
from traceguard.schemas.plan import CompiledStep
from traceguard.schemas.telemetry import (
    ActionType,
    AgentAction,
    ElementFingerprint,
    PageSnapshot,
    TraceStep,
)

from .base import BaseVLMClient, VLMResponse

_QUERY_TERMS = {
    "keyboard": "keyboard", "keyboards": "keyboard",
    "mouse": "mouse", "mice": "mouse",
    "monitor": "monitor", "monitors": "monitor",
    "audio": "audio", "headphone": "audio", "headphones": "audio",
    "speaker": "audio", "speakers": "audio",
    "pen": "pens", "pens": "pens", "chair": "chairs", "chairs": "chairs",
    "desk": "desks", "desks": "desks",
}
_QUERY = re.compile(r"\b(" + "|".join(_QUERY_TERMS) + r")\b", re.IGNORECASE)
_CHECKOUT = re.compile(r"\b(?:checkout|check out|buy|purchase|order)\b", re.IGNORECASE)


def _fail(reason: str) -> AgentAction:
    return AgentAction(action_type=ActionType.FAIL, reasoning=reason)


def _target(
    snapshot: PageSnapshot, element_id: str, kind: ActionType = ActionType.CLICK,
    value: str | None = None,
) -> AgentAction:
    for element in snapshot.interactive_elements:
        if element.id_attr == element_id and element.is_enabled:
            return AgentAction(
                action_type=kind, target_som_id=element.som_id, value=value,
                reasoning=f"{kind.value} #{element_id}",
            )
    return _fail(f"Could not find enabled target #{element_id}")


def _click_button(snapshot: PageSnapshot, labels: set[str]) -> AgentAction:
    for element in snapshot.interactive_elements:
        if element.is_enabled and element.role == "button" and element.text.casefold() in labels:
            return AgentAction(action_type=ActionType.CLICK, target_som_id=element.som_id,
                               reasoning=element.text)
    return _fail(f"No enabled button labeled {', '.join(sorted(labels))}")


def _choose_product(snapshot: PageSnapshot, query: str) -> AgentAction:
    query = query.casefold()
    cheapest = min(
        (item for item in snapshot.structured_items
         if item.price is not None and query in f"{item.title} {item.category or ''}".casefold()),
        key=lambda item: item.price, default=None,
    )
    if cheapest is None:
        return _fail("No visible products with a price")
    for element in snapshot.interactive_elements:
        if (element.som_id in cheapest.associated_som_ids and element.is_enabled
                and element.tag == "a" and element.text.casefold() in {"view details", "inspect"}):
            return AgentAction(
                action_type=ActionType.CLICK, target_som_id=element.som_id,
                reasoning=f"View {cheapest.title}, the lowest-priced item",
            )
    return _fail(f"No detail link for {cheapest.title}")


def _identity(fp: ElementFingerprint) -> str:
    return " ".join([
        fp.id_attr or "", fp.name_attr or "", fp.aria_label or "", fp.text,
    ]).casefold().replace("_", " ").replace("-", " ")


def _deopt_target(
    step: CompiledStep, snapshot: PageSnapshot, params: dict[str, str],
) -> ElementFingerprint | None:
    elements = [fp for fp in snapshot.interactive_elements if fp.is_visible and fp.is_enabled]
    goal = step.semantic_goal.casefold().replace("_", " ").replace("-", " ")
    if goal in {"return to the catalog with the current search",
                "continue past the conditional interstitial"}:
        return next((
            fp for fp in elements if is_branch_navigation(fp, stock=goal.startswith("return"))
        ), None)
    if step.selection_guards:
        item, _ = select_matching_item(step.selection_guards, snapshot, params)
        if item is None:
            return None
        return next((
            fp for fp in elements if fp.som_id in item.associated_som_ids and fp.tag in {"a", "button"}
        ), None)
    if step.action_type == ActionType.FILL:
        inputs = [
            fp for fp in elements if fp.tag == "textarea" or (fp.tag == "input" and fp.input_type in {
                None, "text", "search", "email", "tel", "url", "number", "password",
            })
        ]
        words = next((
            words for hint, words in (
                ("search", ("search", "query", " q ")), ("name", ("name",)),
                ("address", ("address", "shipping")),
            ) if hint in goal
        ), ())
        return next((
            fp for fp in inputs if any(word in f" {_identity(fp)} " for word in words)
            or ("search" in words and fp.input_type == "search")
        ), inputs[0] if inputs else None)
    if step.action_type == ActionType.SELECT_OPTION:
        selects = [fp for fp in elements if fp.tag == "select"]
        return next((
            fp for fp in selects
            if any(word in goal and word in _identity(fp) for word in ("sort", "category"))
        ), selects[0] if selects else None)
    if step.action_type != ActionType.CLICK:
        return None

    path = urlsplit(snapshot.url).path or "/"
    link = "/checkout" if path == "/cart" and "checkout" in goal else (
        "/cart" if "cart link" in goal or "(/cart)" in goal else None
    )
    if link:
        return next((fp for fp in elements if fp.href and urlsplit(fp.href).path == link), None)
    if path == "/" and any(word in goal for word in ("search", "apply", "filter", "submit", "go")):
        words = ("search", "find", "apply", "filter", "submit", "go")
    elif path.startswith(("/product/", "/item/")) and {"cart", "basket"} & set(goal.split()):
        words = ("add", "cart", "bag", "basket", "submit")
    elif path == "/checkout" and ("order" in goal or "checkout" in goal):
        words = ("place", "order", "confirm", "buy", "purchase", "submit")
    else:
        words = tuple(word for word in re.findall(r"\w+", goal) if word not in {"click", "the"})
    buttons = [
        fp for fp in elements if fp.tag == "button" or fp.role == "button"
        or (fp.tag == "input" and fp.input_type == "submit")
    ]
    return next((fp for fp in buttons if any(word in _identity(fp) for word in words)),
                buttons[0] if len(buttons) == 1 else None)


class ScriptedMockVLMClient(BaseVLMClient):
    backend_name = "mock"

    async def decide_next_action(
        self, instruction: str, snapshot: PageSnapshot, history: Sequence[TraceStep],
        *, task_family: str | None = None, task_params: Mapping[str, str] | None = None,
    ) -> VLMResponse:
        started = perf_counter()
        action = self._decide(instruction, snapshot, history, task_family, task_params or {})
        return VLMResponse(action, 920, 48, (perf_counter() - started) * 1000,
                           action.model_dump_json())

    async def decide_deopt_action(
        self, trigger: DeoptTrigger, step: CompiledStep, rendered_value: str | None,
        bound_params: dict[str, str], snapshot: PageSnapshot, deopt_history: list[DeoptStepLog],
        remaining_budget: int, som_image_bytes: bytes | None = None,
    ) -> VLMResponse:
        started = perf_counter()
        blocker = next((
            fp for fp in snapshot.interactive_elements if fp.is_visible and fp.is_enabled
            and is_blocker_dismiss_element(fp, step)
            and not any(log.classified_as_blocker_dismiss and log.target_css == fp.css_selector
                        and log.success for log in deopt_history)
        ), None)
        if blocker:
            action = AgentAction(
                action_type=ActionType.CLICK, target_som_id=blocker.som_id,
                reasoning="Dismiss the blocking overlay",
            )
        elif target := _deopt_target(step, snapshot, bound_params):
            action = AgentAction(
                action_type=step.action_type, target_som_id=target.som_id,
                value=rendered_value, reasoning=step.semantic_goal,
            )
        elif step.action_type in {ActionType.SCROLL, ActionType.WAIT, ActionType.PRESS_KEY}:
            action = AgentAction(action_type=step.action_type, value=rendered_value)
        else:
            action = _fail(f"No live target for {step.semantic_goal}")
        return VLMResponse(action, 780, 42, (perf_counter() - started) * 1000,
                           action.model_dump_json())

    def _decide(
        self, instruction: str, snapshot: PageSnapshot, history: Sequence[TraceStep],
        task_family: str | None, params: Mapping[str, str],
    ) -> AgentAction:
        if task_family is None:
            task_family = ("checkout_cheapest_item" if _CHECKOUT.search(instruction)
                           else "add_cheapest_to_cart")
        if task_family not in {"add_cheapest_to_cart", "checkout_cheapest_item"}:
            return _fail(f"Unsupported mock task family: {task_family}")
        checkout = task_family == "checkout_cheapest_item"
        completed = {
            (step.target_fingerprint.id_attr, step.action.action_type)
            for step in history if step.success and step.target_fingerprint is not None
        }
        url = urlsplit(snapshot.url)
        path = url.path or "/"
        if path == "/":
            query = params.get("query", "").strip()
            if not query:
                terms = params.get("category") or instruction
                match = _QUERY.search(terms.replace("_", " "))
                if not match:
                    return _fail("Specify a product search query")
                query = _QUERY_TERMS[match[1].casefold()]
            if parse_qs(url.query).get("q") == [query]:
                return _choose_product(snapshot, query)
            elements = snapshot.interactive_elements
            search = next((fp for fp in elements if fp.tag == "input" and fp.is_enabled
                           and (fp.input_type == "search" or fp.id_attr == "search-input")), None)
            order = next((fp for fp in elements if fp.tag == "select" and fp.is_enabled
                          and (fp.name_attr in {"sort", "order"} or fp.id_attr == "sort-select")), None)
            for target, kind, value in (
                (search, ActionType.FILL, query),
                (order, ActionType.SELECT_OPTION, "Price: Low to High"),
            ):
                if target and (target.id_attr, kind) not in completed:
                    return AgentAction(action_type=kind, target_som_id=target.som_id, value=value)
            return _click_button(snapshot, {"search / apply", "find items", "go"})
        if path.startswith(("/product/", "/item/")):
            toast = snapshot.landmark_texts.get("toast")
            if toast and snapshot.numeric_landmarks.get("cart_count", 0) == 1:
                if checkout:
                    return _target(snapshot, "cart-link")
                return AgentAction(action_type=ActionType.DONE, value=toast)
            blocker = next((fp for fp in snapshot.interactive_elements
                            if fp.is_enabled and is_dismiss_control(fp)), None)
            if blocker:
                return AgentAction(action_type=ActionType.CLICK, target_som_id=blocker.som_id)
            return _click_button(snapshot, {"add to cart", "add to basket", "put in bag"})
        if checkout and path == "/cart":
            return _target(snapshot, "checkout-btn")
        if checkout and path == "/checkout":
            if ("customer-name", ActionType.FILL) not in completed:
                return _target(snapshot, "customer-name", ActionType.FILL,
                               params.get("customer_name", "TraceGuard Buyer"))
            if ("shipping-address", ActionType.FILL) not in completed:
                return _target(snapshot, "shipping-address", ActionType.FILL,
                               params.get("shipping_address", "123 Test Street"))
            return _target(snapshot, "place-order-btn")
        if checkout and path.startswith("/order/"):
            order = snapshot.landmark_texts.get("order_id")
            return AgentAction(action_type=ActionType.DONE,
                               value=f"Order {order} confirmed" if order else "Order confirmed")
        return _fail(f"Unexpected storefront page: {path}")
