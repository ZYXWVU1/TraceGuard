import asyncio
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import time_ns
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from traceguard.schemas.telemetry import DOMDelta, ElementFingerprint, PageSnapshot

ITEM_IDENTITY_JS = Path(__file__).with_name("item_identity.js").read_text(encoding="utf-8")
_INSPECT_DOM = Path(__file__).with_name("dom_inspector.js").read_text(encoding="utf-8").replace(
    "/* ITEM_IDENTITY */", ITEM_IDENTITY_JS,
)
_AX_ROLES = {
    "alert", "alertdialog", "button", "checkbox", "combobox", "heading", "link",
    "listbox", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "radio",
    "searchbox", "slider", "spinbutton", "status", "switch", "tab", "textbox",
}
_COLORS = ("#00874d", "#205ac9", "#843ab2", "#b94c13", "#b51e51", "#007b88")


def _element_key(fp: ElementFingerprint) -> tuple[str, str | None, str, str | None]:
    return fp.tag, fp.role, fp.text, fp.href


def compute_dom_delta(before: PageSnapshot, after: PageSnapshot) -> DOMDelta:
    before_elements = Counter(map(_element_key, before.interactive_elements))
    after_elements = Counter(map(_element_key, after.interactive_elements))
    before_text = set(before.visible_text_tokens)
    after_text = set(after.visible_text_tokens)
    landmark_keys = before.landmark_texts.keys() | after.landmark_texts.keys()
    landmark_changes = {}
    for key in sorted(landmark_keys):
        previous = before.landmark_texts.get(key)
        current = after.landmark_texts.get(key)
        if previous != current:
            landmark_changes[key] = {"before": previous, "after": current}

    numeric_deltas = {}
    for key, value in sorted(after.numeric_landmarks.items()):
        delta = value - before.numeric_landmarks.get(key, 0.0)
        if key not in before.numeric_landmarks or abs(delta) > 1e-9:
            numeric_deltas[key] = round(delta, 4)

    return DOMDelta(
        url_changed=before.url != after.url,
        prev_url=before.url,
        new_url=after.url,
        dom_hash_changed=before.dom_hash != after.dom_hash,
        added_element_count=sum((after_elements - before_elements).values()),
        removed_element_count=sum((before_elements - after_elements).values()),
        added_text_snippets=sorted(after_text - before_text)[:30],
        removed_text_snippets=sorted(before_text - after_text)[:30],
        landmark_changes=landmark_changes,
        numeric_landmark_deltas=numeric_deltas,
    )


def _dom_hash(snapshot: PageSnapshot) -> str:
    url = urlsplit(snapshot.url)
    path_and_query = url.path + ("?" + url.query if url.query else "")
    parts = [path_and_query, snapshot.landmark_texts, snapshot.numeric_landmarks,
             [_element_key(fp) for fp in snapshot.interactive_elements]]
    stock = [(item.item_id, item.in_stock) for item in snapshot.structured_items
             if item.in_stock is not None]
    if stock:
        parts.append(stock)
    canonical = json.dumps(
        parts,
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


async def _summarize_ax_tree(page: Page) -> str:
    try:
        session = await page.context.new_cdp_session(page)
        try:
            result = await session.send("Accessibility.getFullAXTree")
        finally:
            await session.detach()
    except PlaywrightError:
        return ""

    lines = []
    for node in result.get("nodes", []):
        role = node.get("role", {}).get("value")
        if node.get("ignored") or role not in _AX_ROLES:
            continue
        name = " ".join(node.get("name", {}).get("value", "").split())[:100]
        level = next(
            (p["value"]["value"] for p in node.get("properties", []) if p["name"] == "level"),
            None,
        )
        label = f"{role} {level}" if level is not None else role
        lines.append(f"{label}: {name}" if name else label)
        if len(lines) == 60:
            break
    return "\n".join(lines)


def _write_artifacts(raw: bytes, directory: Path, step_index: int,
                     snapshot: PageSnapshot) -> tuple[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / f"step_{step_index:02d}_raw.png"
    som_path = directory / f"step_{step_index:02d}_som.png"
    raw_path.write_bytes(raw)
    with Image.open(BytesIO(raw)) as source:
        marked = source.convert("RGB")
    draw = ImageDraw.Draw(marked)
    font = ImageFont.load_default()
    scale_x = marked.width / snapshot.viewport_width
    scale_y = marked.height / snapshot.viewport_height
    for fp in snapshot.interactive_elements:
        box = fp.bbox
        left, top = round(box.x * scale_x), round(box.y * scale_y)
        right = round((box.x + box.width) * scale_x)
        bottom = round((box.y + box.height) * scale_y)
        color = _COLORS[(fp.som_id - 1) % len(_COLORS)]
        draw.rectangle((left, top, right, bottom), outline=color, width=2)
        badge = f"[{fp.som_id}]"
        badge_width = round(draw.textlength(badge, font=font)) + 6
        x = max(0, min(left, marked.width - badge_width))
        y = max(0, min(top - 16, marked.height - 16))
        draw.rectangle((x, y, x + badge_width, y + 15), fill=color)
        draw.text((x + 3, y + 1), badge, fill="white", font=font)
    marked.save(som_path)
    return str(raw_path), str(som_path)


class Observer:
    def __init__(self, data_dir: Path | str = ".traceguard_data") -> None:
        self.artifacts_dir = Path(data_dir).resolve() / "artifacts"

    async def observe(
        self,
        page: Page,
        trace_id: str = "observation",
        step_index: int = 0,
        *,
        save_artifacts: bool = True,
        fast_mode: bool = False,
    ) -> PageSnapshot:
        inspected = await page.evaluate(_INSPECT_DOM)
        snapshot = PageSnapshot(
            **inspected, dom_hash="", timestamp_ms=time_ns() // 1_000_000,
            axtree_summary="" if fast_mode else await _summarize_ax_tree(page),
        )
        snapshot.dom_hash = _dom_hash(snapshot)
        if save_artifacts and not fast_mode:
            # Playwright otherwise changes inline styles to hide carets during capture.
            raw = await page.screenshot(type="png", caret="initial", timeout=5000)
            snapshot.screenshot_path, snapshot.som_screenshot_path = await asyncio.to_thread(
                _write_artifacts, raw, self.artifacts_dir / trace_id, step_index, snapshot
            )
        return snapshot
