import re

from traceguard.schemas.plan import ParameterSpec
from traceguard.schemas.telemetry import ActionType

from .aligner import AlignedStepGroup
from .exceptions import CompilationError

_VALUE_ACTIONS = {ActionType.FILL, ActionType.SELECT_OPTION, ActionType.PRESS_KEY}


def _affixes(value: str, param: str) -> set[tuple[str, str]]:
    return {
        (value[:match.start()], value[match.end():])
        for match in re.finditer(re.escape(param), value, flags=re.IGNORECASE)
    } if param else set()


def lift_parameters(
    aligned_groups: list[AlignedStepGroup],
) -> tuple[list[ParameterSpec], dict[int, tuple[str | None, list[str]]]]:
    parameters: dict[str, ParameterSpec] = {}
    templates: dict[int, tuple[str | None, list[str]]] = {}
    reserved_names = {key for group in aligned_groups for trace, _ in group.entries
                      for key in trace.task_params}
    for group in aligned_groups:
        index = group.aligned_index
        _, sample = group.entries[0]
        if sample.action.action_type not in _VALUE_ACTIONS:
            continue
        values = [step.action.value for _, step in group.entries]
        if len(set(values)) == 1:
            templates[index] = values[0], []
            continue
        if any(value is None for value in values):
            raise CompilationError(f"Step {index} varies between present and missing action values")
        strings = [value for value in values if value is not None]
        keys = sorted(set.intersection(*(set(trace.task_params) for trace, _ in group.entries)))
        known = {key: [trace.task_params[key] for trace, _ in group.entries] for key in keys}

        prefix = suffix = ""
        name = next(
            (key for key, observed in known.items() if all(
                value.strip().casefold() == param.strip().casefold()
                for value, param in zip(strings, observed, strict=True)
            )),
            None,
        )
        if name is None:
            for key, observed in known.items():
                common = set.intersection(*(
                    _affixes(value, param)
                    for value, param in zip(strings, observed, strict=True)
                ))
                if common:
                    name = key
                    prefix, suffix = min(common)
                    break
        if name is None:
            targets = [step.target_fingerprint for _, step in group.entries]
            hints = {fp.name_attr or fp.id_attr for fp in targets if fp is not None}
            hint = hints.pop() if len(hints) == 1 else None
            base = re.sub(r"\W+", "_", (hint or "").casefold()).strip("_") or f"param_step_{index}"
            if base[0].isdigit():
                base = f"param_{base}"
            name = base
            ordinal = 2
            while name in reserved_names or (
                name in parameters and parameters[name].observed_values != list(dict.fromkeys(strings))
            ):
                name = f"{base}_{ordinal}"
                ordinal += 1

        observed_values = known.get(name, strings) if prefix or suffix else strings
        parameter = parameters.setdefault(name, ParameterSpec(name=name))
        parameter.observed_values = list(dict.fromkeys([*parameter.observed_values, *observed_values]))
        parameter.used_in_steps.append(index)
        templates[index] = f"{prefix}{{{{{name}}}}}{suffix}", [name]
    return list(parameters.values()), templates
