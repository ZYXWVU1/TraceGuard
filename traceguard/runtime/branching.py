import re
from urllib.parse import urlsplit

from traceguard.compiler.guard_evaluator import evaluate_branch_predicate, evaluate_pre_guards
from traceguard.schemas.plan import (
    BranchActionStep,
    BranchPredicate,
    BranchPredicateType,
    CompiledStep,
    GuardCondition,
    GuardPhase,
    GuardType,
    LocatorStrategy,
    PolymorphicLocator,
)
from traceguard.schemas.telemetry import (
    ActionType,
    ElementFingerprint,
    PageSnapshot,
    SideEffectLevel,
)

_STOCK_MESSAGES = ("out of stock", "sold out")
_ADD = re.compile(r"\badd to (?:cart|basket|bag)\b|\bput in bag\b")
_CONTINUE = re.compile(r"^(?:continue|confirm|verify|proceed|yes)\b", re.I)
_BACK = re.compile(r"^(?:back to (?:catalog|products|shop)|continue shopping)\b", re.I)


def is_add_control(fp: ElementFingerprint) -> bool:
    identity = f"{fp.id_attr or ''} {fp.name_attr or ''} {fp.text} {fp.aria_label or ''}"
    return bool(_ADD.search(re.sub(r"[-_]", " ", identity.casefold())))


def is_branch_navigation(fp: ElementFingerprint, *, stock: bool) -> bool:
    return bool(
        fp.is_visible and fp.is_enabled and fp.role in {"link", "button"}
        and (_BACK if stock else _CONTINUE).search((fp.aria_label or fp.text).strip())
    )


def detect_conditional_state_predicate(
    snapshot: PageSnapshot, failed_step: CompiledStep,
) -> BranchPredicate | None:
    if failed_step.action_type == ActionType.CLICK:
        intent = " ".join([failed_step.semantic_goal, *(
            loc.expr for loc in failed_step.polymorphic_locators
        )]).casefold()
        if _ADD.search(re.sub(r"[-_]", " ", intent)) and not any(
            fp.is_visible and fp.is_enabled and is_add_control(fp)
            for fp in snapshot.interactive_elements
        ):
            for phrase in _STOCK_MESSAGES:
                predicate = BranchPredicate(
                    predicate_type=BranchPredicateType.TEXT_CONTAINS, params={"substring": phrase},
                )
                if evaluate_branch_predicate(predicate, snapshot):
                    return predicate

    if any(is_branch_navigation(fp, stock=False) for fp in snapshot.interactive_elements):
        path_guards = [
            guard.model_copy(update={"params": {"path_regex": guard.params["path_regex"]}})
            for guard in failed_step.pre_guards
            if guard.guard_type == GuardType.URL_PATTERN and "path_regex" in guard.params
        ]
        if path_guards and not evaluate_pre_guards(path_guards, snapshot, {}).passed:
            return BranchPredicate(
                predicate_type=BranchPredicateType.URL_MATCHES,
                params={"path_regex": f"^{re.escape(urlsplit(snapshot.url).path or '/')}$"},
            )
    return None


def stock_selection_guards(step_index: int) -> list[GuardCondition]:
    return [
        GuardCondition(
            guard_id=f"branch-{step_index}-{kind.value}", phase=GuardPhase.SELECTION,
            guard_type=kind, description=description, params=params,
        )
        for kind, description, params in (
            (GuardType.ITEM_IN_STOCK, "Select an available product", {}),
            (GuardType.ITEM_QUERY_RELEVANCE, "Match the search query", {"param_name": "query"}),
            (GuardType.ITEM_PRICE_EXTREMUM, "Select the lowest available price",
             {"mode": "min", "item_type": "product_card"}),
        )
    ]


def synthesize_branch_step(
    step: CompiledStep, fp: ElementFingerprint | None, locators: list[PolymorphicLocator],
    effect: SideEffectLevel, *, reselect_item: bool = False,
) -> BranchActionStep:
    if reselect_item:
        locators = [PolymorphicLocator(
            rank=1, strategy=LocatorStrategy.ITEM_SEMANTIC_MATCH, expr="guarded_product",
            action_text_hint=fp.text if fp else None,
        )]
    return BranchActionStep(
        semantic_goal=step.semantic_goal, action_type=step.action_type,
        value_template=step.value_template, side_effect_level=effect,
        requires_human_approval=step.requires_human_approval,
        polymorphic_locators=locators, selection_guards=step.selection_guards,
        post_guards=step.post_guards,
    )
