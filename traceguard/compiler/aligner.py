import re
from collections import Counter
from dataclasses import dataclass
from statistics import median
from urllib.parse import unquote, urlparse

from traceguard.schemas.telemetry import ActionType, RawTrace, SideEffectLevel, TraceStep

from .exceptions import TraceAlignmentError

_ENTITY_ID = re.compile(
    r"(?:prod_[\w-]+|ord-[\w-]+|[0-9]+|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})",
    re.IGNORECASE,
)
_Signature = tuple[str, str, str]


@dataclass
class AlignedStepGroup:
    aligned_index: int
    entries: list[tuple[RawTrace, TraceStep]]
    signature_occurrence: int = 0


def step_signature(step: TraceStep) -> _Signature:
    path = urlparse(step.before_url).path or "/"
    detail_id = (
        step.selected_item.item_id
        if step.selected_item and step.selected_item.item_type == "product_detail" else None
    )
    path_shape = "/".join(
        "{id}" if _ENTITY_ID.fullmatch(segment) or unquote(segment) == detail_id else segment
        for segment in path.split("/")
    )
    fp = step.target_fingerprint
    if fp is None:
        slot = (step.action.value or "down").casefold() if step.action.action_type == (
            ActionType.SCROLL
        ) else ""
    elif step.selected_item and step.selected_item.item_type == "product_card":
        slot = f"item_card:{fp.text.strip().casefold()}"
    elif fp.id_attr:
        slot = f"id:{fp.id_attr}"
    elif fp.name_attr:
        slot = f"name:{fp.name_attr}"
    else:
        slot = f"role:{fp.role}:{fp.tag}:{fp.text.strip().casefold()[:30]}"
    return step.action.action_type.value, path_shape, slot


def match_signatures(reference: list[_Signature], other: list[_Signature]) -> dict[int, int]:
    """Map reference indices to other indices using a longest common subsequence."""
    lengths = [[0] * (len(other) + 1) for _ in range(len(reference) + 1)]
    for i in range(len(reference) - 1, -1, -1):
        for j in range(len(other) - 1, -1, -1):
            lengths[i][j] = (1 + lengths[i + 1][j + 1] if reference[i] == other[j]
                             else max(lengths[i + 1][j], lengths[i][j + 1]))

    matched = {}
    i = j = 0
    while i < len(reference) and j < len(other):
        if reference[i] == other[j]:
            matched[i] = j
            i += 1
            j += 1
        elif lengths[i + 1][j] > lengths[i][j + 1]:
            i += 1
        else:
            j += 1
    return matched


def _must_align(step: TraceStep) -> bool:
    return (step.side_effect_level != SideEffectLevel.READ_ONLY
            or step.action.action_type in {ActionType.FILL, ActionType.SELECT_OPTION,
                                           ActionType.PRESS_KEY}
            or step.selected_item is not None or step.dom_delta.url_changed
            or (step.action.action_type == ActionType.CLICK and step.dom_delta.dom_hash_changed))


def align_traces(cleaned_traces: list[tuple[RawTrace, list[TraceStep]]]) -> list[AlignedStepGroup]:
    if not cleaned_traces:
        return []
    middle_length = median(len(steps) for _, steps in cleaned_traces)
    ref_trace, ref_steps = min(cleaned_traces, key=lambda entry: abs(len(entry[1]) - middle_length))
    reference = [step_signature(step) for step in ref_steps]
    if not reference:
        raise TraceAlignmentError(f"Trace {ref_trace.trace_id} has no compilable steps")

    common = set(range(len(reference)))
    alignments = []
    for trace, steps in cleaned_traces:
        matched = match_signatures(reference, [step_signature(step) for step in steps])
        missing = common.difference(matched)
        extra = set(range(len(steps))).difference(matched.values())
        if len(common.intersection(matched)) * 5 < len(reference) * 4 or any(
            _must_align(ref_steps[i]) for i in missing
        ):
            i = min(missing)
            raise TraceAlignmentError(
                f"Trace {trace.trace_id} diverged at backbone step {i} {reference[i]!r} "
                f"from trace {ref_trace.trace_id} ({len(matched)}/{len(reference)} matched)"
            )
        for i in sorted(extra):
            if _must_align(steps[i]):
                raise TraceAlignmentError(
                    f"Trace {trace.trace_id} has unmatched core step {i} "
                    f"{step_signature(steps[i])!r}"
                )
        common.intersection_update(matched)
        alignments.append(matched)

    groups = []
    occurrences: Counter[_Signature] = Counter()
    for index, i in enumerate(sorted(common)):
        signature = reference[i]
        groups.append(AlignedStepGroup(index, [
            (trace, steps[matched[i]])
            for (trace, steps), matched in zip(cleaned_traces, alignments, strict=True)
        ], signature_occurrence=occurrences[signature]))
        occurrences[signature] += 1
    return groups
