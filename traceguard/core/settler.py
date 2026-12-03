from contextlib import suppress
from time import perf_counter

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

_QUIESCENCE = """
([quiet, limit]) => new Promise((resolve) => {
    const loading = '[aria-busy="true"], .loading-skeleton, .spinner, [data-loading="true"]';
    let lastMutation = performance.now();
    let checkTimer;
    let deadline;
    const finish = () => {
        observer.disconnect();
        clearTimeout(checkTimer);
        clearTimeout(deadline);
        resolve();
    };
    const check = () => {
        clearTimeout(checkTimer);
        const remaining = quiet - (performance.now() - lastMutation);
        if (remaining <= 0 && !document.querySelector(loading)) finish();
        else checkTimer = setTimeout(check, Math.max(remaining, 16));
    };
    const observer = new MutationObserver(() => {
        lastMutation = performance.now();
        check();
    });
    observer.observe(document.body || document.documentElement, {
        childList: true, subtree: true, attributes: true, characterData: true
    });
    deadline = setTimeout(finish, limit);
    check();
})
"""


async def wait_for_dom_quiescence(
    page: Page, quiet_window_ms: int = 120, max_wait_ms: int = 3000,
) -> float:
    """Wait for a quiet DOM with no loading indicator, returning elapsed milliseconds."""
    if quiet_window_ms < 0 or max_wait_ms < 0:
        raise ValueError("Settling durations must be non-negative")
    started = perf_counter()
    for attempt in range(2):
        remaining = max_wait_ms - (perf_counter() - started) * 1000
        if remaining < 1:
            break
        try:
            with suppress(PlaywrightTimeoutError):
                await page.wait_for_load_state("domcontentloaded", timeout=min(400, remaining))
            remaining = max_wait_ms - (perf_counter() - started) * 1000
            if remaining >= 1:
                await page.evaluate(_QUIESCENCE, [quiet_window_ms, remaining])
            break
        except PlaywrightError as exc:
            if attempt or not any(
                text in str(exc).lower()
                for text in ("execution context was destroyed", "cannot find context")
            ):
                raise
    return (perf_counter() - started) * 1000
