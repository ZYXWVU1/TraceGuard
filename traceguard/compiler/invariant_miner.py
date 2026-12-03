import re
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from urllib.parse import parse_qs, urlparse

from traceguard.schemas.plan import GuardCondition, GuardPhase, GuardType, ParameterSpec
from traceguard.schemas.telemetry import (
    ActionType,
    PageSnapshot,
    RawTrace,
    StructuredItem,
    TraceStatus,
    TraceStep,
)

from .aligner import AlignedStepGroup, match_signatures, step_signature
from .dce import prune_trace_steps
from .guard_evaluator import (
    TOLERANCE,
    evaluate_post_guards,
    evaluate_pre_guards,
    evaluate_selection_guards,
)

_RESULT_BOUND = {"key": "result_count", "min_value": 1.0}


def _signature_key(step: TraceStep) -> str:
    return sha256(repr(step_signature(step)).encode()).hexdigest()[:16]


def _url_pattern(urls: list[str]) -> dict:
    parsed = [urlparse(url) for url in urls]
    path_shapes: dict[int, list[list[str]]] = defaultdict(list)
    for url in parsed:
        parts = (url.path or "/").split("/")
        path_shapes[len(parts)].append(parts)

    def segment_pattern(parts: tuple[str, ...]) -> str:
        if len(set(parts)) == 1:
            return re.escape(parts[0])
        return "[^/?#]+" if all(parts) else "[^/?#]*"

    patterns = [
        "/".join(segment_pattern(parts) for parts in zip(*paths, strict=True))
        for _, paths in sorted(path_shapes.items())
    ]
    path_regex = patterns[0] if len(patterns) == 1 else "(?:" + "|".join(patterns) + ")"
    queries = [parse_qs(url.query, keep_blank_values=True) for url in parsed]
    required = {
        key: values[0] if len(values) == 1 else values
        for key, values in sorted(queries[0].items())
        if all(query.get(key) == values for query in queries)
    }
    return {"path_regex": f"^{path_regex}$", "required_query_params": required}


def _extrema(
    group: AlignedStepGroup, selected: list[StructuredItem],
) -> list[tuple[GuardType, str, str]]:
    item_type = selected[0].item_type
    if any(item.item_type != item_type for item in selected):
        return []
    steps = [step for _, step in group.entries]
    if any(len(step.before_structured_items) < 2 for step in steps):
        return []
    pools = [
        [item for item in step.before_structured_items if item.item_type == item_type]
        for step in steps
    ]
    result = []
    for field, kind, modes in (
        ("price", GuardType.ITEM_PRICE_EXTREMUM, ("min", "max")),
        ("rating", GuardType.ITEM_RATING_EXTREMUM, ("max",)),
    ):
        values = [[getattr(item, field) for item in pool] for pool in pools]
        observed = [getattr(item, field) for item in selected]
        if (any(not row for row in values)
                or any(value is None or not isfinite(value)
                       for row in [*values, observed] for value in row)
                or not any(max(row) - min(row) > TOLERANCE for row in values)):
            continue
        for mode in modes:
            extremum = min if mode == "min" else max
            if all(abs(actual - extremum(row)) <= TOLERANCE
                   for actual, row in zip(observed, values, strict=True)):
                result.append((kind, mode, item_type))
    return result


def mine_step_guards(
    group: AlignedStepGroup, parameters: list[ParameterSpec],
) -> tuple[list[GuardCondition], list[GuardCondition], list[GuardCondition]]:
    by_phase: dict[GuardPhase, list[GuardCondition]] = {phase: [] for phase in GuardPhase}
    steps = [step for _, step in group.entries]
    signature = _signature_key(steps[0])
    occurrence = group.signature_occurrence

    def add(phase: GuardPhase, kind: GuardType, description: str, params: dict,
            *, semantic: bool = True) -> None:
        guards = by_phase[phase]
        guards.append(GuardCondition(
            guard_id=(f"{group.aligned_index}:{phase.value}:{kind.value}:{len(guards)}:"
                      f"{signature}:{occurrence}"),
            phase=phase, guard_type=kind, description=description, params=params,
            is_semantic=semantic,
        ))

    pre, selection, post = GuardPhase.PRE, GuardPhase.SELECTION, GuardPhase.POST
    deltas = [step.dom_delta for step in steps]
    add(pre, GuardType.URL_PATTERN, "Check the starting URL",
        _url_pattern([step.before_url for step in steps]))
    all_url_changed = all(delta.url_changed for delta in deltas)
    if all_url_changed:
        add(post, GuardType.URL_PATTERN, "Check the destination URL",
            _url_pattern([step.after_url for step in steps]))

    selected = [step.selected_item for step in steps if step.selected_item is not None]
    if len(selected) == len(steps):
        if all(item.in_stock is True for item in selected):
            add(selection, GuardType.ITEM_IN_STOCK, "Require the selected item to be in stock", {})
        if all(any(item.item_type == "product_card" for item in step.before_structured_items)
               for step in steps):
            add(pre, GuardType.NUMERIC_LANDMARK_BOUND, "Require at least one result", _RESULT_BOUND)
        for kind, mode, item_type in _extrema(group, selected):
            field = "price" if kind == GuardType.ITEM_PRICE_EXTREMUM else "rating"
            add(selection, kind, f"Require the {mode} {field} for {item_type}",
                {"mode": mode, "item_type": item_type})
        for parameter in parameters:
            queries = [trace.task_params.get(parameter.name, "").strip().casefold()
                       for trace, _ in group.entries]
            if all(query and query in f"{item.title} {item.category or ''}".casefold()
                   for query, item in zip(queries, selected, strict=True)):
                add(selection, GuardType.ITEM_QUERY_RELEVANCE,
                    f"Match the item title or category to {{{{{parameter.name}}}}}",
                    {"param_name": parameter.name, "match_fields": ["title", "category"]})

    numeric_keys = set.intersection(*(set(delta.numeric_landmark_deltas) for delta in deltas))
    for key in sorted(numeric_keys):
        values = [delta.numeric_landmark_deltas[key] for delta in deltas]
        if all(isfinite(value) for value in values) and max(values) - min(values) <= TOLERANCE:
            add(post, GuardType.NUMERIC_LANDMARK_DELTA, f"Verify {key} changes by {values[0]:+g}",
                {"key": key, "expected_delta": values[0], "tolerance": TOLERANCE})

    landmark_keys = set.intersection(*(set(delta.landmark_changes) for delta in deltas))
    for key in sorted(landmark_keys):
        values = [delta.landmark_changes[key].get("after") for delta in deltas]
        if all(value is not None for value in values):
            value = values[0] if len(set(values)) == 1 else None
            description = f"Verify {key} is {value!r}" if value is not None else f"Verify {key} exists"
            add(post, GuardType.LANDMARK_VALUE, description,
                {"key": key, "expected_value": value, "presence_only": value is None})

    if (steps[0].action.action_type not in {ActionType.FILL, ActionType.SELECT_OPTION}
            and all(delta.dom_hash_changed for delta in deltas)):
        add(post, GuardType.DOM_TRANSITION, "Verify the page changed",
            {"require_dom_hash_changed": True, "require_url_changed": all_url_changed},
            semantic=False)
    return by_phase[pre], by_phase[selection], by_phase[post]


def _trace_snapshots(trace: RawTrace) -> dict[tuple[str, str], PageSnapshot]:
    """Recover snapshot fields available in Phase 1 traces without inventing numeric values."""
    snapshots: dict[tuple[str, str], PageSnapshot] = {}

    def snapshot(url: str, dom_hash: str) -> PageSnapshot:
        key = url, dom_hash
        if key not in snapshots:
            snapshots[key] = PageSnapshot(
                url=url, title="", dom_hash=dom_hash, timestamp_ms=0,
                viewport_width=0, viewport_height=0,
            )
        return snapshots[key]

    for step in trace.steps:
        before = snapshot(step.before_url, step.before_dom_hash)
        after = snapshot(step.after_url, step.after_dom_hash)
        before.structured_items = step.before_structured_items
        for name, change in step.dom_delta.landmark_changes.items():
            if change.get("before") is not None:
                before.landmark_texts[name] = change["before"]
            if change.get("after") is not None:
                after.landmark_texts[name] = change["after"]
        after.landmark_texts.update({
            name: text for name, text in before.landmark_texts.items()
            if name not in step.dom_delta.landmark_changes
        })

    for step in reversed(trace.steps):
        before = snapshots[step.before_url, step.before_dom_hash]
        after = snapshots[step.after_url, step.after_dom_hash]
        before.landmark_texts.update({
            name: text for name, text in after.landmark_texts.items()
            if name not in step.dom_delta.landmark_changes
        })
    return snapshots


def falsify_guards(
    guards: list[GuardCondition], validation_traces: list[RawTrace], step_index: int | None = None,
    *, reference_groups: list[AlignedStepGroup] | None = None, drop_falsified: bool = True,
) -> list[GuardCondition]:
    """Check hypotheses against successful held-out traces and drop or annotate violations.

    Mined guard IDs identify the originating step by signature and occurrence. Reference groups
    can supply sequence context for repeated signatures. An explicit index supports authored guards.
    """
    indexed: dict[tuple[int, str | None, int], list[GuardCondition]] = defaultdict(list)
    for guard in guards:
        parts = guard.guard_id.split(":")
        index = step_index if step_index is not None else int(parts[0])
        signature, occurrence = (parts[4], int(parts[5])) if (
            len(parts) == 6 and step_index is None
        ) else (None, 0)
        indexed[index, signature, occurrence].append(guard)
    reference = [step_signature(group.entries[0][1]) for group in reference_groups or []]
    group_positions = {group.aligned_index: index
                       for index, group in enumerate(reference_groups or [])}
    counts: Counter[str] = Counter()
    for trace in validation_traces:
        if trace.status != TraceStatus.SUCCESS:
            continue
        steps, _ = prune_trace_steps(trace)
        snapshots = _trace_snapshots(trace)
        matched = match_signatures(reference, [step_signature(step) for step in steps])
        by_signature: dict[str, list[TraceStep]] = defaultdict(list)
        raw_by_signature: dict[str, list[TraceStep]] = defaultdict(list)
        for step in steps:
            by_signature[_signature_key(step)].append(step)
        for step in trace.steps:
            if step.success:
                raw_by_signature[_signature_key(step)].append(step)

        for (index, signature, occurrence), candidates in indexed.items():
            position = group_positions.get(index)
            if position in matched:
                step = steps[matched[position]]
            elif signature is not None:
                observations = by_signature[signature]
                if occurrence >= len(observations):
                    observations = raw_by_signature[signature]
                if occurrence >= len(observations):
                    continue
                step = observations[occurrence]
            elif reference_groups is None and 0 <= index < len(steps):
                step = steps[index]
            else:
                continue
            before = snapshots[step.before_url, step.before_dom_hash].model_copy(
                update={"structured_items": step.before_structured_items},
            )
            after = snapshots[step.after_url, step.after_dom_hash]
            params = trace.task_params
            results = (
                evaluate_pre_guards(candidates, before, params),
                evaluate_selection_guards(candidates, before, step.selected_item, params),
                evaluate_post_guards(candidates, after, step.dom_delta, params),
            )
            counts.update({v.guard_id for result in results for v in result.violations})

    return [
        guard.model_copy(update={"falsified_count": guard.falsified_count + counts[guard.guard_id]})
        for guard in guards
        if not (drop_falsified and guard.falsified_count + counts[guard.guard_id])
    ]
