from collections import Counter

from traceguard.schemas.plan import GuardCondition, LocatorStrategy, PolymorphicLocator
from traceguard.schemas.telemetry import ActionType

from .aligner import AlignedStepGroup
from .exceptions import CompilationError


def _invariant(values: list[str | None]) -> str | None:
    return values[0] if len(set(values)) == 1 else None


def _css_identifier(value: str) -> str:
    # CSS escapes keep IDs and class names with punctuation or leading digits usable.
    return "".join(
        character if (character.isalnum() and (index or not character.isdecimal())
                      and not (index == 1 and value[0] == "-" and character.isdecimal()))
        or character == "_" or (character == "-" and len(value) > 1)
        else f"\\{ord(character):x} "
        for index, character in enumerate(value)
    )


def _quoted(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\a ").replace("\r", "\\d ")


def synthesize_locators(
    group: AlignedStepGroup, selection_guards: list[GuardCondition],
) -> list[PolymorphicLocator]:
    steps = [step for _, step in group.entries]
    kind = steps[0].action.action_type
    if kind in {ActionType.SCROLL, ActionType.WAIT}:
        return []
    fps = [step.target_fingerprint for step in steps if step.target_fingerprint is not None]
    if not fps and kind == ActionType.PRESS_KEY:
        return [PolymorphicLocator(rank=1, strategy=LocatorStrategy.STRUCTURAL_CSS, expr="body")]
    if len(fps) != len(steps):
        raise CompilationError(f"Step {group.aligned_index} has missing target fingerprints")

    locators: list[PolymorphicLocator] = []
    seen: set[tuple[LocatorStrategy, str]] = set()

    def add(
        strategy: LocatorStrategy, expr: str, score: float = 1.0, hint: str | None = None,
    ) -> None:
        css_strategies = {LocatorStrategy.ID_CSS, LocatorStrategy.NAME_ATTR,
                          LocatorStrategy.STRUCTURAL_CSS}
        identity = (LocatorStrategy.STRUCTURAL_CSS if strategy in css_strategies else strategy,
                    expr)
        if expr and identity not in seen:
            locators.append(PolymorphicLocator(
                rank=len(locators) + 1, strategy=strategy, expr=expr,
                stability_score=score, action_text_hint=hint,
            ))
            seen.add(identity)

    if selection_guards and all(
        fp.parent_item_id and len(step.before_structured_items) >= 2
        for fp, step in zip(fps, steps, strict=True)
    ):
        add(LocatorStrategy.ITEM_SEMANTIC_MATCH, "match_by_selection_guards",
            hint=_invariant([fp.text.strip() for fp in fps]) or None)
    if testid := _invariant([fp.data_testid for fp in fps]):
        add(LocatorStrategy.DATA_TESTID, testid)
    if element_id := _invariant([fp.id_attr for fp in fps]):
        add(LocatorStrategy.ID_CSS, f"#{_css_identifier(element_id)}")
    role = _invariant([fp.role for fp in fps])
    label = _invariant([fp.aria_label or fp.text for fp in fps])
    if role and label:
        add(LocatorStrategy.ARIA_ROLE, f"role={role}[name='{_quoted(label)}']")
    tag = _invariant([fp.tag for fp in fps])
    if tag and (name := _invariant([fp.name_attr for fp in fps])):
        add(LocatorStrategy.NAME_ATTR, f"{tag}[name='{_quoted(name)}']")

    anchors = Counter(
        anchor for fp in fps
        for anchor in {(entry.relation, entry.anchor_text) for entry in fp.relative_anchors
                       if entry.anchor_text}
    )
    for (relation, text), count in sorted(anchors.items(), key=lambda pair: (-pair[1], pair[0])):
        if count * 5 >= len(fps) * 4:
            add(LocatorStrategy.RELATIVE_ANCHOR, f"{relation}:{text}", count / len(fps))

    if css := _invariant([fp.css_selector for fp in fps]):
        add(LocatorStrategy.STRUCTURAL_CSS, css)
    else:
        classes = Counter((fp.tag, cls) for fp in fps for cls in set(fp.classes) if cls)
        if classes:
            (class_tag, cls), count = min(classes.items(), key=lambda pair: (-pair[1], pair[0]))
            add(LocatorStrategy.STRUCTURAL_CSS, f"{class_tag}.{_css_identifier(cls)}", count / len(fps))

    if xpath := _invariant([fp.xpath for fp in fps]):
        add(LocatorStrategy.XPATH, xpath)
    if not locators:
        raise CompilationError(f"Step {group.aligned_index} has no usable locator")
    return locators
