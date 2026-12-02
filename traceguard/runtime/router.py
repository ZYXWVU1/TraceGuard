import re

from traceguard.schemas.execution import RouteMatch
from traceguard.schemas.plan import CompiledPlan, ParameterSpec
from traceguard.schemas.telemetry import SideEffectLevel
from traceguard.storage.plan_store import PlanStore

from .exceptions import PlanNotFoundError
from .param_binder import validate_params

_WORDS = re.compile(r"[^\W_]+")
_COMMON_WORDS = set(
    "a an the and as by for from in into of on or to with is it me please then "
    "click fill set press select verify change changes s".split()
)
_CHECKOUT_INTENT = re.compile(
    r"\b(?:checkout|check out|place (?:an? |the )?order|buy and ship|order for|"
    r"purchase and checkout)\b"
)
_CART_INTENT = re.compile(
    r"\b(?:add (?:it )?to (?:the )?cart|put (?:it )?in (?:the )?cart)\b"
)
_QUERY_TERMS = {
    "keyboard": "keyboard", "keyboards": "keyboard", "mouse": "mouse", "mice": "mouse",
    "monitor": "monitor", "monitors": "monitor", "audio": "audio",
    "headphones": "audio", "headphone": "audio", "speaker": "audio", "speakers": "audio",
    "headset": "audio", "headsets": "audio",
}
_QUERY_PATTERN = re.compile(
    r"\b(?:search(?:\s+for)?|find|buy|get|cheapest|lowest[- ]priced?)\s+"
    r"(?:(?:the|an?)\s+)?(?:cheapest\s+|lowest[- ]priced?\s+)?"
    r"([^\W_][\w -]{0,60}?)"
    r"(?=\s+(?:and|then|to|from|in|under|with|for|at)\b|[,;.!?]|$)",
    re.IGNORECASE,
)
_NAME_START = (
    r"\b(?:(?:customer[\s_-]+)?name(?:\s*[:=]\s*|\s+)|(?<!search )for\s+)"
)
_ADDRESS_START = r"\b(?:(?:shipping[\s_-]+)?address(?:\s*[:=]\s*|\s+)|at\s+)"


def _words(text: str) -> list[str]:
    return _WORDS.findall(text.casefold())


def _extract_query(instruction: str, parameter: ParameterSpec) -> str | None:
    clause = _QUERY_PATTERN.search(instruction.strip())
    search_text = clause[1] if clause else re.split(
        _ADDRESS_START, instruction, maxsplit=1, flags=re.IGNORECASE,
    )[0]
    terms = dict(_QUERY_TERMS)
    terms.update({
        " ".join(_words(value)): value for value in parameter.observed_values if _words(value)
    })
    alternatives = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
    match = re.search(rf"\b(?:{alternatives})\b", " ".join(_words(search_text)))
    if match:
        return terms[match[0]]
    if clause:
        return re.sub(r"\s+(?:item|product)s?$", "", clause[1].strip(), flags=re.IGNORECASE)
    return None


def _extract_parameter(instruction: str, parameter: ParameterSpec) -> str | None:
    name = parameter.name.casefold()
    if name in {"query", "q", "search", "search_term", "search_query", "product_query"}:
        return _extract_query(instruction, parameter)
    if name in {"customer_name", "name"}:
        pattern = rf"{_NAME_START}(.+?)(?=[\s,]+(?:to\s+)?{_ADDRESS_START}|$)"
    elif name in {"shipping_address", "address"}:
        pattern = rf"{_ADDRESS_START}(.+?)(?=\s+{_NAME_START}|$)"
    else:
        label = r"[\s_-]+".join(map(re.escape, name.split("_")))
        pattern = rf"\b{label}\s*[:=]\s*([^;]+)"
    match = re.search(pattern, instruction.strip(), re.IGNORECASE)
    return match[1].strip(" ,.;") if match else None


def extract_params(
    plan: CompiledPlan, instruction: str, explicit_params: dict[str, str] | None = None,
) -> dict[str, str]:
    bindings = dict(explicit_params or {})
    for parameter in plan.parameters:
        if parameter.name not in bindings:
            value = _extract_parameter(instruction, parameter)
            if value:
                bindings[parameter.name] = value
    return bindings


class LocalIntentRouter:
    def __init__(self, plan_store: PlanStore, min_confidence: float = 0.45) -> None:
        self.plan_store = plan_store
        self.min_confidence = min_confidence

    def route_explicit(
        self, task_family: str, params: dict[str, str], plan_id: str | None = None,
    ) -> tuple[CompiledPlan, RouteMatch]:
        if plan_id is not None:
            try:
                plan = self.plan_store.load_plan(plan_id)
            except KeyError as exc:
                raise PlanNotFoundError(f"Plan not found: {plan_id}") from exc
            if plan.is_invalidated:
                raise PlanNotFoundError(f"Plan is invalidated: {plan_id}")
        else:
            plan = self.plan_store.load_latest_plan(task_family)
            if plan is None:
                raise PlanNotFoundError(f"No compiled plan for {task_family!r}")
        return plan, self._match(plan, params, 1.0, "explicit_family_or_plan_id")

    def route_instruction(
        self, instruction: str, explicit_params: dict[str, str] | None = None,
    ) -> tuple[CompiledPlan, RouteMatch] | None:
        words = _words(instruction)
        normalized = " ".join(words)
        tokens = set(words) - _COMMON_WORDS
        checkout = bool(_CHECKOUT_INTENT.search(normalized))
        cart_only = not checkout and bool(_CART_INTENT.search(normalized))
        families = sorted({row["task_family"] for row in self.plan_store.list_plans(limit=-1)})
        best_plan = None
        best_confidence = 0.0
        best_reason = ""
        for family in families:
            plan = self.plan_store.load_latest_plan(family)
            if plan is None:
                continue
            family_terms = set(_words(family)) - _COMMON_WORDS
            step_terms = {
                word for step in plan.steps for word in _words(step.semantic_goal)
            } - _COMMON_WORDS - family_terms
            overlap = 2 * len(tokens & family_terms) + len(tokens & step_terms)
            confidence = 0.7 * min(1.0, overlap / max(4, len(tokens)))
            has_checkout = any(
                step.requires_human_approval
                or step.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT
                for step in plan.steps
            )
            reason = "keyword_overlap"
            if checkout or cart_only:
                aligned = checkout == has_checkout
                # Require domain evidence as well as the action phrase for cart-only requests.
                if aligned and (checkout or overlap):
                    confidence += 0.45
                    reason = "checkout_intent" if checkout else "cart_only_intent"
                elif not aligned:
                    confidence -= 0.5
            confidence = min(1.0, confidence)
            if confidence > best_confidence:
                best_plan, best_confidence, best_reason = plan, confidence, reason
        if best_plan is None or best_confidence < self.min_confidence:
            return None
        params = extract_params(best_plan, instruction, explicit_params)
        return best_plan, self._match(best_plan, params, best_confidence, best_reason)

    @staticmethod
    def _match(
        plan: CompiledPlan, params: dict[str, str], confidence: float, reason: str,
    ) -> RouteMatch:
        return RouteMatch(
            plan_id=plan.plan_id, task_family=plan.task_family, version=plan.version,
            confidence=confidence, extracted_params=validate_params(plan, params),
            matched_reason=reason,
        )
