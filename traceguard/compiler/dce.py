from traceguard.schemas.telemetry import ActionType, RawTrace, SideEffectLevel, TraceStep

_NOISE = {ActionType.DONE, ActionType.FAIL, ActionType.WAIT}
_CYCLE_BARRIERS = {ActionType.FILL, ActionType.SELECT_OPTION, ActionType.SCROLL}


def _without_cycles(steps: list[TraceStep]) -> list[TraceStep]:
    kept = []
    index = 0
    while index < len(steps):
        initial_hash = steps[index].before_dom_hash
        current_hash = initial_hash
        cycle_end = index - 1
        for end in range(index, len(steps)):
            step = steps[end]
            if (step.side_effect_level != SideEffectLevel.READ_ONLY
                    or step.action.action_type in _CYCLE_BARRIERS
                    or step.before_dom_hash != current_hash):
                break
            current_hash = step.after_dom_hash
            if current_hash and current_hash == initial_hash:
                cycle_end = end
        if cycle_end >= index:
            index = cycle_end + 1
        else:
            kept.append(steps[index])
            index += 1
    return kept


def _same_input(left: TraceStep, right: TraceStep) -> bool:
    first, second = left.target_fingerprint, right.target_fingerprint
    if not first or not second or left.after_url != right.before_url:
        return False
    if first.id_attr and second.id_attr:
        return first.id_attr == second.id_attr
    return bool(first.css_selector and first.css_selector == second.css_selector)


def prune_trace_steps(trace: RawTrace) -> tuple[list[TraceStep], int]:
    """Eliminate unsuccessful actions, read-only cycles, and redundant adjacent actions."""
    filtered = [step for step in trace.steps if step.success and step.action.action_type not in _NOISE]
    kept: list[TraceStep] = []
    for step in _without_cycles(filtered):
        kind = step.action.action_type
        previous = kept[-1] if kept else None
        if (previous and previous.action.action_type == kind
                and previous.side_effect_level != SideEffectLevel.IRREVERSIBLE_COMMIT
                and step.side_effect_level != SideEffectLevel.IRREVERSIBLE_COMMIT):
            if kind == ActionType.FILL and _same_input(previous, step):
                kept[-1] = step
                continue
            if (kind == ActionType.SCROLL and step.side_effect_level == SideEffectLevel.READ_ONLY
                    and previous.side_effect_level == SideEffectLevel.READ_ONLY
                    and (step.action.value or "down").casefold()
                    == (previous.action.value or "down").casefold()):
                continue
        kept.append(step)
    return (
        [step.model_copy(update={"step_index": index}) for index, step in enumerate(kept)],
        len(trace.steps) - len(kept),
    )
