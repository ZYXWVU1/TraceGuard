import re
from collections.abc import Mapping
from math import isfinite
from urllib.parse import parse_qs, urlparse

from traceguard.schemas.plan import (
    GuardCondition,
    GuardEvalResult,
    GuardPhase,
    GuardType,
    GuardViolation,
)
from traceguard.schemas.telemetry import DOMDelta, PageSnapshot, StructuredItem

TOLERANCE = 1e-6
_EXTREMUM_FIELDS = {
    GuardType.ITEM_PRICE_EXTREMUM: "price",
    GuardType.ITEM_RATING_EXTREMUM: "rating",
}


def _matches_query(
    guard: GuardCondition, item: StructuredItem, bound_params: Mapping[str, str],
) -> bool:
    query = bound_params.get(guard.params["param_name"], "").strip().casefold()
    return bool(query and query in _item_text(guard, item).casefold())


def _item_text(guard: GuardCondition, item: StructuredItem) -> str:
    return " ".join(
        str(getattr(item, field, None) or "")
        for field in guard.params.get("match_fields", ["title", "category"])
    ).strip()


def _evaluate(
    guards: list[GuardCondition],
    phase: GuardPhase,
    snapshot: PageSnapshot,
    bound_params: Mapping[str, str],
    candidate: StructuredItem | None = None,
    delta: DOMDelta | None = None,
) -> GuardEvalResult:
    active = [guard for guard in guards if guard.phase == phase]
    violations: list[GuardViolation] = []

    def fail(guard: GuardCondition, message: str, expected: object, actual: object) -> None:
        violations.append(GuardViolation(
            guard_id=guard.guard_id, phase=phase, guard_type=guard.guard_type,
            is_semantic=guard.is_semantic, message=message, expected=expected, actual=actual,
        ))

    relevance = [guard for guard in active if guard.guard_type == GuardType.ITEM_QUERY_RELEVANCE]
    relevant_items = [
        item for item in snapshot.structured_items
        if all(_matches_query(guard, item, bound_params) for guard in relevance)
    ] if phase == GuardPhase.SELECTION else []
    for guard in active:
        params = guard.params
        match guard.guard_type:
            case GuardType.URL_PATTERN:
                parsed = urlparse(snapshot.url)
                path = parsed.path or "/"
                query = parse_qs(parsed.query, keep_blank_values=True)
                pattern = params["path_regex"]
                if not re.fullmatch(pattern, path):
                    fail(guard, f"URL path {path!r} does not match {pattern!r}", pattern, path)
                for key, expected in params.get("required_query_params", {}).items():
                    values = expected if isinstance(expected, list) else [expected]
                    actual = query.get(key)
                    if actual != values:
                        fail(guard, f"URL query parameter {key!r} differs", expected,
                             actual[0] if actual and len(actual) == 1 else actual)

            case GuardType.ITEM_QUERY_RELEVANCE:
                name = params["param_name"]
                query_value = bound_params.get(name)
                if candidate is None or not _matches_query(guard, candidate, bound_params):
                    message = (f"Missing non-empty binding for {name!r}" if not (
                        query_value and query_value.strip()
                    ) else f"Selected item does not match {name}={query_value!r}")
                    fail(guard, message, query_value or f"a value for {name}",
                         _item_text(guard, candidate) if candidate else None)

            case GuardType.ITEM_PRICE_EXTREMUM | GuardType.ITEM_RATING_EXTREMUM:
                field, mode, item_type = _EXTREMUM_FIELDS[guard.guard_type], params["mode"], (
                    params["item_type"]
                )
                pool = [item for item in relevant_items if item.item_type == item_type]
                values = [getattr(item, field) for item in pool]
                if not values or any(value is None or not isfinite(value) for value in values):
                    fail(guard, f"Cannot establish the {mode} {field} for visible {item_type} items",
                         f"one or more visible {item_type} items with numeric {field}", values)
                    continue
                expected = (min if mode == "min" else max)(values)
                actual = getattr(candidate, field) if candidate else None
                if (candidate is None or candidate.item_type != item_type or actual is None
                        or not isfinite(actual) or abs(actual - expected) > TOLERANCE):
                    fail(guard, f"Selected item {field} {actual} violates the {mode} {field} "
                         f"invariant (expected {expected})", expected, actual)

            case GuardType.NUMERIC_LANDMARK_DELTA:
                key, expected = params["key"], params["expected_delta"]
                actual = delta.numeric_landmark_deltas.get(key) if delta else None
                if delta is not None and actual is None and key in snapshot.numeric_landmarks:
                    # Phase 1 omits unchanged numeric landmarks from DOMDelta.
                    actual = 0.0
                if (actual is None or not isfinite(actual)
                        or abs(actual - expected) > params.get("tolerance", TOLERANCE)):
                    fail(guard, f"{key} changed by {actual}, expected {expected}", expected, actual)

            case GuardType.NUMERIC_LANDMARK_BOUND:
                key, minimum = params["key"], params["min_value"]
                actual = snapshot.numeric_landmarks.get(key)
                if actual is None and key == "result_count":
                    actual = sum(item.item_type == "product_card"
                                 for item in snapshot.structured_items)
                if actual is None or not isfinite(actual) or actual < minimum - TOLERANCE:
                    fail(guard, f"{key} is {actual}, expected at least {minimum}", minimum, actual)

            case GuardType.LANDMARK_VALUE:
                key = params["key"]
                actual = snapshot.landmark_texts.get(key)
                if params.get("presence_only"):
                    if actual is None:
                        fail(guard, f"Landmark {key!r} is missing", "present", actual)
                elif actual != params["expected_value"]:
                    expected = params["expected_value"]
                    fail(guard, f"Landmark {key!r} is {actual!r}, expected {expected!r}",
                         expected, actual)

            case GuardType.DOM_TRANSITION:
                for field in ("dom_hash_changed", "url_changed"):
                    actual = getattr(delta, field) if delta else None
                    if params.get(f"require_{field}") and actual is not True:
                        fail(guard, f"Expected transition flag {field} to be true", True, actual)

    return GuardEvalResult(passed=not violations, checked_count=len(active), violations=violations)


def evaluate_pre_guards(
    guards: list[GuardCondition], before_snapshot: PageSnapshot, bound_params: Mapping[str, str],
) -> GuardEvalResult:
    return _evaluate(guards, GuardPhase.PRE, before_snapshot, bound_params)


def evaluate_selection_guards(
    guards: list[GuardCondition], before_snapshot: PageSnapshot,
    candidate_item: StructuredItem | None, bound_params: Mapping[str, str],
) -> GuardEvalResult:
    return _evaluate(guards, GuardPhase.SELECTION, before_snapshot, bound_params, candidate_item)


def evaluate_post_guards(
    guards: list[GuardCondition], after_snapshot: PageSnapshot, dom_delta: DOMDelta,
    bound_params: Mapping[str, str],
) -> GuardEvalResult:
    return _evaluate(guards, GuardPhase.POST, after_snapshot, bound_params, delta=dom_delta)


def select_matching_item(
    selection_guards: list[GuardCondition], before_snapshot: PageSnapshot,
    bound_params: Mapping[str, str],
) -> tuple[StructuredItem | None, GuardEvalResult]:
    best_failure = None
    for item in before_snapshot.structured_items:
        result = evaluate_selection_guards(selection_guards, before_snapshot, item, bound_params)
        if result.passed:
            return item, result
        if best_failure is None or len(result.violations) < len(best_failure.violations):
            best_failure = result
    if best_failure is None:
        best_failure = evaluate_selection_guards(
            selection_guards, before_snapshot, None, bound_params,
        ).model_copy(update={"passed": False})
    return None, best_failure
