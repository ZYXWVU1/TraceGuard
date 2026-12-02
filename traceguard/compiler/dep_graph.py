import re

from traceguard.schemas.plan import (
    CompiledPlan,
    CompiledStep,
    DataFlowEdge,
    GuardPhase,
    GuardType,
    LocatorStrategy,
    StepDependencyGraph,
)
from traceguard.schemas.telemetry import ActionType, SideEffectLevel

_SEARCH_ARTIFACTS = ("search_query", "sort_order", "category_filter")
_REFRESH_ARTIFACTS = {*_SEARCH_ARTIFACTS, "result_list"}


def _infer_artifacts(
    step: CompiledStep, previous_writers: dict[str, int],
) -> tuple[list[str], list[str]]:
    kind = step.action_type
    goal = step.semantic_goal
    if kind == ActionType.FILL:
        goal = goal.split(" with ", 1)[0]
    elif kind == ActionType.SELECT_OPTION:
        goal = goal.split(" to ", 1)[0]
    target_text = " ".join([goal, *(loc.expr for loc in step.polymorphic_locators)])
    words = set(re.findall(r"[a-z0-9]+", target_text.casefold()))
    if kind == ActionType.FILL:
        if {"checkout", "shipping", "customer"} & words or any(
            guard.guard_type == GuardType.URL_PATTERN
            and re.fullmatch(guard.params["path_regex"], "/checkout")
            for guard in step.pre_guards
        ):
            return ["checkout_page"], ["shipping_form"]
        if {"search", "q", "searchbox"} & words:
            return [], ["search_query"]
    if kind == ActionType.SELECT_OPTION:
        if "sort" in words:
            return [], ["sort_order"]
        if "category" in words:
            return [], ["category_filter"]
    if kind != ActionType.CLICK:
        return [], []
    if step.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT:
        return ["cart_state", "shipping_form"], ["committed_order"]
    if {"add", "cart"} <= words or any(
        guard.guard_type == GuardType.NUMERIC_LANDMARK_DELTA
        and guard.params.get("key") == "cart_count"
        for guard in step.post_guards
    ):
        return ["selected_item", "product_page"], ["cart_state"]
    if (re.search(r"/(?:cart|checkout)\b", target_text, re.IGNORECASE)
            or "checkout" in words or {"cart", "link"} <= words
            or any(guard.guard_type == GuardType.URL_PATTERN and any(
                re.fullmatch(guard.params["path_regex"], path) for path in ("/cart", "/checkout")
            ) for guard in step.post_guards)):
        return ["cart_state"], ["checkout_page"]
    if step.selection_guards or any(
        loc.strategy == LocatorStrategy.ITEM_SEMANTIC_MATCH for loc in step.polymorphic_locators
    ):
        return ["result_list"], ["selected_item", "product_page"]
    if {"search", "apply"} & words:
        return [artifact for artifact in _SEARCH_ARTIFACTS if artifact in previous_writers], [
            "result_list",
        ]
    return [], []


def build_dependency_graph(steps: list[CompiledStep]) -> StepDependencyGraph:
    graph = StepDependencyGraph()
    latest_writers: dict[str, int] = {}
    for step in sorted(steps, key=lambda entry: entry.step_index):
        index = step.step_index
        reads, writes = _infer_artifacts(step, latest_writers)
        graph.step_reads[index] = reads
        graph.step_writes[index] = writes
        for artifact in reads:
            if artifact in latest_writers:
                graph.edges.append(DataFlowEdge(
                    producer_step=latest_writers[artifact], consumer_step=index, artifact=artifact,
                ))
        latest_writers.update((artifact, index) for artifact in writes)
    return graph


def compute_rollback_window(
    plan: CompiledPlan, failed_step_index: int, failed_phase: GuardPhase,
    violated_guard_types: list[GuardType], *, relevant_item_available: bool | None = None,
) -> list[int]:
    """Return only the failed step and any reachable producers needed to refresh stale results.

    The caller may report whether a relevant candidate is still visible. With an unknown
    candidate state, a relevance violation defaults to refreshing the result list.
    """
    steps = {step.step_index: step for step in plan.steps}
    if failed_step_index not in steps:
        raise ValueError(f"Unknown step index {failed_step_index}")
    if steps[failed_step_index].side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT:
        return []  # A commit is either gated or may already have taken effect.

    types = set(violated_guard_types)
    relevance_failed = GuardType.ITEM_QUERY_RELEVANCE in types
    stale_results = (relevance_failed if relevant_item_available is None
                     else not relevant_item_available)
    if (failed_phase != GuardPhase.SELECTION or not stale_results
            or not {GuardType.ITEM_PRICE_EXTREMUM, GuardType.ITEM_QUERY_RELEVANCE} & types):
        return [failed_step_index]

    barrier = max((index for index, step in steps.items()
                   if index < failed_step_index
                   and step.side_effect_level == SideEffectLevel.IRREVERSIBLE_COMMIT), default=-1)
    indices = {failed_step_index}
    pending = [failed_step_index]
    while pending:
        consumer = pending.pop()
        artifacts = {"result_list"} if consumer == failed_step_index else _REFRESH_ARTIFACTS
        for edge in plan.dependency_graph.edges:
            if (edge.consumer_step == consumer and edge.artifact in artifacts
                    and edge.producer_step > barrier and edge.producer_step not in indices):
                indices.add(edge.producer_step)
                pending.append(edge.producer_step)
    return sorted(indices)
