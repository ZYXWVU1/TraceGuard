import json
import re
from hashlib import sha256
from urllib.parse import urlsplit

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from traceguard.compiler.locator_synth import _css_identifier, _quoted
from traceguard.core.actions import classify_side_effect
from traceguard.schemas.deopt import HotPatchRecord
from traceguard.schemas.plan import (
    BranchActionStep,
    BranchPredicate,
    CompiledPlan,
    CompiledStep,
    ConditionalBranch,
    GuardPhase,
    LocatorStrategy,
    PolymorphicLocator,
    TransientBlockerRule,
)
from traceguard.schemas.telemetry import (
    ActionType,
    AgentAction,
    ElementFingerprint,
    PageSnapshot,
    SideEffectLevel,
)

from .locator_resolver import locate_on_page


def apply_conditional_branch_patch(
    step: CompiledStep, predicate: BranchPredicate, branch_steps: list[BranchActionStep],
    resume_at_step_index: int, description: str, *, trigger_phase: GuardPhase = GuardPhase.PRE,
) -> HotPatchRecord:
    if resume_at_step_index <= step.step_index or trigger_phase == GuardPhase.SELECTION:
        raise ValueError("A conditional branch needs a PRE or POST trigger and a forward resume")
    existing = next((branch for branch in step.branches
                     if branch.predicate == predicate and branch.trigger_phase == trigger_phase), None)
    if existing is None:
        identity = json.dumps(
            [step.step_index, trigger_phase.value, predicate.model_dump(mode="json")],
            sort_keys=True,
        )
        existing = ConditionalBranch(
            branch_id=f"branch-{sha256(identity.encode()).hexdigest()[:16]}",
            description=description, trigger_phase=trigger_phase, predicate=predicate,
            branch_steps=branch_steps, resume_at_step_index=resume_at_step_index,
        )
        step.branches.append(existing)
    return HotPatchRecord(
        target_step_index=step.step_index, patch_type="conditional_branch",
        summary=existing.description, forked_branch_id=existing.branch_id,
    )

BLOCKER_LOCATOR_STRATEGIES = {
    LocatorStrategy.DATA_TESTID, LocatorStrategy.ID_CSS, LocatorStrategy.ARIA_ROLE,
    LocatorStrategy.STRUCTURAL_CSS,
}
_DISMISS = re.compile(r"\b(?:close|dismiss|no thanks|cancel)\b|×")
_BUSINESS = re.compile(r"\b(?:account|order|payment|checkout|pay|purchase|cart|subscribe|delete)\b")
_OVERLAY = re.compile(r"\b(?:modal|dialog|overlay|popup|cookie|banner|promo)\b")
_ENTITY_ID = re.compile(
    r"(?i)(?:prod_[a-z0-9_]+|ord-\d+|\d+|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
)


def is_dismiss_control(fp: ElementFingerprint) -> bool:
    if fp.tag not in {"button", "a", "input"} and fp.role != "button":
        return False
    if fp.href and not fp.href.startswith("#"):
        return False
    label = " ".join([fp.text, fp.aria_label or ""]).casefold()
    identity = " ".join([
        label, fp.id_attr or "", *fp.classes, fp.xpath,
    ]).casefold().replace("-", " ").replace("_", " ")
    return bool(
        not _BUSINESS.search(identity)
        and (_DISMISS.search(identity) or ("accept" in label and _OVERLAY.search(identity)))
    )


def is_blocker_dismiss_element(fp: ElementFingerprint, step: CompiledStep) -> bool:
    goal = step.semantic_goal.casefold().replace("-", " ").replace("_", " ")
    return not (_DISMISS.search(goal) and _OVERLAY.search(goal)) and is_dismiss_control(fp)


async def is_safe_dismiss_target(page: Page, fp: ElementFingerprint) -> bool:
    """A learned dismissal must still be a read-only control outside form submission."""
    if not is_dismiss_control(fp) or classify_side_effect(
        AgentAction(action_type=ActionType.CLICK), fp,
    ) != SideEffectLevel.READ_ONLY:
        return False
    try:
        return bool(await page.locator(fp.css_selector).first.evaluate(
            "(el) => !el.form || el.type === 'button'", timeout=150,
        ))
    except PlaywrightError:
        return False


def synthesize_hot_patch_locators(fp: ElementFingerprint) -> list[PolymorphicLocator]:
    candidates = [
        (LocatorStrategy.DATA_TESTID, fp.data_testid),
        (LocatorStrategy.ID_CSS, f"#{_css_identifier(fp.id_attr)}" if fp.id_attr else None),
    ]
    if fp.role and (label := (fp.aria_label or fp.text).strip()):
        candidates.append((LocatorStrategy.ARIA_ROLE, f"role={fp.role}[name='{_quoted(label)}']"))
    if fp.name_attr:
        candidates.append((LocatorStrategy.NAME_ATTR, f"{fp.tag}[name='{_quoted(fp.name_attr)}']"))
    if anchor := next((anchor for anchor in fp.relative_anchors if anchor.anchor_text.strip()), None):
        candidates.append((LocatorStrategy.RELATIVE_ANCHOR, f"{anchor.relation}:{anchor.anchor_text}"))
    candidates.append((LocatorStrategy.STRUCTURAL_CSS, fp.css_selector))
    return [
        PolymorphicLocator(rank=rank, strategy=strategy, expr=expr, hit_count=1)
        for rank, (strategy, expr) in enumerate(
            ((strategy, expr) for strategy, expr in candidates if expr), 1,
        )
    ]


async def verify_hot_patch_locators(
    page: Page, snapshot: PageSnapshot, fp: ElementFingerprint,
) -> list[PolymorphicLocator]:
    verified = []
    for candidate in synthesize_hot_patch_locators(fp):
        if candidate.strategy == LocatorStrategy.RELATIVE_ANCHOR:
            relation, _, text = candidate.expr.partition(":")
            matches = [
                element for element in snapshot.interactive_elements if element.is_enabled
                and any(anchor.relation == relation
                        and anchor.anchor_text.strip().casefold() == text.strip().casefold()
                        for anchor in element.relative_anchors)
            ]
            if matches == [fp]:
                verified.append(candidate)
            continue
        try:
            locator = locate_on_page(page, candidate.strategy, candidate.expr)
            if await locator.count() == 1 and await locator.evaluate(
                "(el, selector) => el.ownerDocument.querySelector(selector) === el",
                fp.css_selector, timeout=150,
            ):
                verified.append(candidate)
        except (PlaywrightError, ValueError):
            continue
    return verified


def apply_permanent_locator_patch(
    step: CompiledStep, healed_fp: ElementFingerprint, failed_locator_exprs: list[str],
    *, verified_locators: list[PolymorphicLocator] | None = None,
) -> HotPatchRecord:
    semantic, retained, demoted, promoted, added = [], [], [], [], []
    existing = {(loc.strategy, loc.expr): loc for loc in step.polymorphic_locators}
    candidates = (synthesize_hot_patch_locators(healed_fp) if verified_locators is None
                  else [loc.model_copy() for loc in verified_locators])
    for fresh in candidates:
        loc = existing.pop((fresh.strategy, fresh.expr), None)
        if loc is None:
            added.append(fresh)
            loc = fresh
        else:
            loc.hit_count += 1
            if loc.expr in failed_locator_exprs:
                loc.fail_count += 2
        promoted.append(loc)
    for loc in existing.values():
        if loc.expr in failed_locator_exprs:
            loc.fail_count += 2
        if loc.strategy == LocatorStrategy.ITEM_SEMANTIC_MATCH:
            semantic.append(loc)
        elif loc.expr in failed_locator_exprs:
            demoted.append(loc)
        else:
            retained.append(loc)
    step.polymorphic_locators = [*semantic, *promoted, *retained, *demoted]
    for rank, loc in enumerate(step.polymorphic_locators, 1):
        loc.rank = rank
    return HotPatchRecord(
        target_step_index=step.step_index, patch_type="locator_hot_patch",
        added_locators=[loc.model_copy() for loc in added],
        demoted_locator_exprs=list(dict.fromkeys(loc.expr for loc in demoted)),
        summary=f"Promoted {len(promoted)} locators for {healed_fp.css_selector}",
    )


def apply_transient_blocker_patch(
    plan: CompiledPlan, dismiss_fp: ElementFingerprint, current_url: str,
) -> HotPatchRecord:
    locator = next(
        loc for loc in synthesize_hot_patch_locators(dismiss_fp)
        if loc.strategy in BLOCKER_LOCATOR_STRATEGIES
    )
    rule = next((
        rule for rule in plan.transient_blockers
        if (rule.dismiss_locator_strategy, rule.dismiss_locator_expr) == (locator.strategy, locator.expr)
    ), None)
    if rule is None:
        path = urlsplit(current_url).path or "/"
        path_regex = "^" + "/".join(
            "[^/]+" if _ENTITY_ID.fullmatch(segment) else re.escape(segment)
            for segment in path.split("/")
        ) + "$"
        identity = f"{locator.strategy.value}:{locator.expr}"
        rule = TransientBlockerRule(
            rule_id=sha256(identity.encode()).hexdigest()[:16], url_path_regex=path_regex,
            dismiss_locator_strategy=locator.strategy, dismiss_locator_expr=locator.expr,
            dismiss_text_hint=(dismiss_fp.aria_label or dismiss_fp.text).strip() or None,
        )
        plan.transient_blockers.append(rule)
    else:
        rule.hit_count += 1
    return HotPatchRecord(
        target_step_index=-1, patch_type="transient_blocker_rule",
        learned_blocker_rule=rule.model_copy(), summary=f"Learned dismissal for {locator.expr}",
    )
