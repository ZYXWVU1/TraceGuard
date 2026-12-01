import re
from collections.abc import Mapping, Sequence
from time import perf_counter
from urllib.parse import urlsplit

from traceguard.schemas.telemetry import ActionType, AgentAction, PageSnapshot, TraceStep

from .base import BaseVLMClient, VLMResponse

_QUERY_TERMS = {
    "keyboard": "keyboard", "keyboards": "keyboard",
    "mouse": "mouse", "mice": "mouse",
    "monitor": "monitor", "monitors": "monitor",
    "audio": "audio", "headphone": "audio", "headphones": "audio",
    "speaker": "audio", "speakers": "audio",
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


def _choose_product(snapshot: PageSnapshot) -> AgentAction:
    cheapest = min(
        (item for item in snapshot.structured_items if item.price is not None),
        key=lambda item: item.price, default=None,
    )
    if cheapest is None:
        return _fail("No visible products with a price")
    for element in snapshot.interactive_elements:
        if (element.som_id in cheapest.associated_som_ids and element.is_enabled
                and element.text.casefold() == "view details"):
            return AgentAction(
                action_type=ActionType.CLICK, target_som_id=element.som_id,
                reasoning=f"View {cheapest.title}, the lowest-priced item",
            )
    return _fail(f"No View Details link for {cheapest.title}")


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
        path = urlsplit(snapshot.url).path or "/"
        if path == "/":
            query = params.get("query", "").strip()
            if not query:
                terms = params.get("category") or instruction
                match = _QUERY.search(terms.replace("_", " "))
                if not match:
                    return _fail("Specify a keyboard, mouse, monitor, or audio query")
                query = _QUERY_TERMS[match[1].casefold()]
            if ("search-input", ActionType.FILL) not in completed:
                return _target(snapshot, "search-input", ActionType.FILL, query)
            if ("sort-select", ActionType.SELECT_OPTION) not in completed:
                return _target(snapshot, "sort-select", ActionType.SELECT_OPTION, "Price: Low to High")
            if ("search-btn", ActionType.CLICK) not in completed:
                return _target(snapshot, "search-btn")
            return _choose_product(snapshot)
        if path.startswith("/product/"):
            if snapshot.landmark_texts.get("toast") != "Added to cart!":
                return _target(snapshot, "add-to-cart-btn")
            if checkout:
                return _target(snapshot, "cart-link")
            return AgentAction(action_type=ActionType.DONE, value="Added to cart!")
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
        return _fail(f"Unexpected ByteMart page: {path}")
