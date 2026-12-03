import json
import re
from datetime import UTC, datetime
from hashlib import sha256
from urllib.parse import urlparse

from traceguard.schemas.plan import (
    CompilationStats,
    CompiledPlan,
    CompiledStep,
    GuardCondition,
    GuardType,
)
from traceguard.schemas.telemetry import (
    ActionType,
    RawTrace,
    SideEffectLevel,
    TraceStatus,
    TraceStep,
)

from .aligner import align_traces
from .dce import prune_trace_steps
from .dep_graph import build_dependency_graph
from .exceptions import CompilationError, InsufficientTracesError
from .invariant_miner import mine_step_guards
from .locator_synth import synthesize_locators
from .param_lifter import lift_parameters

_SEVERITY = {
    SideEffectLevel.READ_ONLY: 0,
    SideEffectLevel.REVERSIBLE_WRITE: 1,
    SideEffectLevel.IRREVERSIBLE_COMMIT: 2,
}


def _semantic_goal(
    step: TraceStep, template: str | None,
    selection_guards: list[GuardCondition], post_guards: list[GuardCondition],
) -> str:
    kind = step.action.action_type
    target = step.target_fingerprint
    label = ""
    if target:
        label = target.aria_label or target.id_attr or target.name_attr or target.text or target.tag
        if target.href and urlparse(target.href).path in {"/cart", "/checkout"}:
            label += f" ({urlparse(target.href).path})"
    if kind == ActionType.FILL:
        return f"Fill {label} with {template}"
    if kind == ActionType.SELECT_OPTION:
        return f"Set {label} to {template}"
    if kind == ActionType.PRESS_KEY:
        return f"Press {template}" + (f" on {label}" if label else "")
    if kind == ActionType.SCROLL:
        return f"Scroll {template or 'down'}"

    price = next((guard for guard in selection_guards
                  if guard.guard_type == GuardType.ITEM_PRICE_EXTREMUM), None)
    query = next((guard for guard in selection_guards
                  if guard.guard_type == GuardType.ITEM_QUERY_RELEVANCE), None)
    if price:
        adjective = "lowest" if price.params["mode"] == "min" else "highest"
        matching = f" matching {{{{{query.params['param_name']}}}}}" if query else ""
        return f"Select the {adjective}-price item{matching} and click {label}"

    change = next((guard for guard in post_guards
                   if guard.guard_type == GuardType.NUMERIC_LANDMARK_DELTA
                   and guard.params["key"] == "cart_count"), None)
    verification = (f" and verify cart_count changes by {change.params['expected_delta']:+g}"
                    if change else "")
    return f"Click {label}{verification}"


class MultiTraceCompiler:
    def __init__(self, min_traces: int = 2) -> None:
        if min_traces < 2:
            raise ValueError("Compilation requires at least two traces")
        self.min_traces = min_traces

    def compile(
        self, task_family: str, traces: list[RawTrace], version: int = 1,
    ) -> CompiledPlan:
        if not task_family.strip() or version < 1:
            raise CompilationError("A non-empty task family and positive plan version are required")
        successful: dict[str, RawTrace] = {}
        for trace in traces:
            if trace.status == TraceStatus.SUCCESS and trace.task_family in {None, task_family}:
                successful.setdefault(trace.trace_id, trace)
        sources = list(successful.values())
        if len(sources) < self.min_traces:
            raise InsufficientTracesError(
                f"Need at least {self.min_traces} successful traces for {task_family!r}; "
                f"found {len(sources)}"
            )

        cleaned = []
        pruned_count = 0
        for trace in sources:
            steps, pruned = prune_trace_steps(trace)
            cleaned.append((trace, steps))
            pruned_count += pruned
        groups = align_traces(cleaned)
        parameters, templates = lift_parameters(groups)

        steps = []
        all_guards = []
        for group in groups:
            pre, selection, post = mine_step_guards(group, parameters)
            template, bound_names = templates.get(group.aligned_index, (None, []))
            _, sample = group.entries[0]
            if sample.action.action_type == ActionType.SCROLL:
                template = (sample.action.value or "down").casefold()
            effect = max((step.side_effect_level for _, step in group.entries), key=_SEVERITY.get)
            if effect == SideEffectLevel.READ_ONLY and sample.action.action_type == ActionType.CLICK and all(
                step.selected_item is not None and step.selected_item.item_type == "product_card"
                and step.dom_delta.url_changed for _, step in group.entries
            ):
                # Navigation can open a sold-out detail page so the add step can fork recovery.
                selection = [guard for guard in selection if guard.guard_type != GuardType.ITEM_IN_STOCK]
            steps.append(CompiledStep(
                step_index=group.aligned_index,
                semantic_goal=_semantic_goal(sample, template, selection, post),
                action_type=sample.action.action_type, value_template=template,
                bound_param_names=bound_names, side_effect_level=effect,
                requires_human_approval=effect == SideEffectLevel.IRREVERSIBLE_COMMIT,
                polymorphic_locators=synthesize_locators(group, selection),
                pre_guards=pre, selection_guards=selection, post_guards=post,
            ))
            all_guards.extend([*pre, *selection, *post])

        plan = CompiledPlan(
            plan_id="", task_family=task_family, version=version, created_at_iso="",
            source_trace_ids=list(successful), start_url_path=urlparse(sources[0].start_url).path
            or "/", parameters=parameters, steps=steps, dependency_graph=build_dependency_graph(steps),
            stats=CompilationStats(
                source_trace_count=len(sources),
                raw_steps_total=sum(len(trace.steps) for trace in sources),
                pruned_steps_total=pruned_count, compiled_step_count=len(steps),
                lifted_parameter_count=len(parameters), total_guards_mined=len(all_guards),
                semantic_guards_mined=sum(guard.is_semantic for guard in all_guards),
                total_locators_synthesized=sum(len(step.polymorphic_locators) for step in steps),
            ),
        )
        identity = json.dumps(plan.model_dump(
            mode="json", exclude={
                "transient_blockers": True, "deopt_count": True, "is_invalidated": True,
                "steps": {"__all__": {"branches"}},
            },
        ), sort_keys=True)
        digest = sha256(identity.encode()).hexdigest()[:12]
        family_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", task_family).strip("_-")[:100] or "family"
        plan.plan_id = f"{family_slug}_v{version}_{digest}"
        plan.created_at_iso = datetime.now(UTC).isoformat()
        return plan
