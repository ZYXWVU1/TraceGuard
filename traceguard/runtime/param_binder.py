import re

from traceguard.schemas.plan import CompiledPlan

from .exceptions import MissingParameterError

_PLACEHOLDER = re.compile(r"\{\{([^{}]*)\}\}")


def validate_params(plan: CompiledPlan, provided_params: dict[str, str]) -> dict[str, str]:
    missing = [
        parameter.name for parameter in plan.parameters
        if not (provided_params.get(parameter.name) or "").strip()
    ]
    if missing:
        raise MissingParameterError(missing)
    return dict(provided_params)


def render_value_template(template: str | None, bound_params: dict[str, str]) -> str | None:
    if template is None:
        return None
    names = dict.fromkeys(match.strip() for match in _PLACEHOLDER.findall(template))
    missing = [name for name in names if name not in bound_params]
    if missing:
        raise MissingParameterError(missing)
    return _PLACEHOLDER.sub(lambda match: str(bound_params[match[1].strip()]), template)
