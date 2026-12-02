import asyncio
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib import import_module

from playwright.async_api import async_playwright
from playwright.sync_api import sync_playwright

from traceguard.core.actions import classify_side_effect
from traceguard.core.interpreter import Tier0Interpreter
from traceguard.runtime.orchestrator import TraceGuardRuntime
from traceguard.schemas.telemetry import SideEffectLevel

_INSTALL = "Install optional external extras: pip install -e '.[external]'"


def _load_gym():
    try:
        import_module("browsergym.core")
        return import_module("gymnasium")
    except ImportError as exc:
        raise RuntimeError(_INSTALL) from exc


async def _require_read_or_reversible_action(page, snapshot, action, target, index) -> bool:
    return classify_side_effect(action, target) != SideEffectLevel.IRREVERSIBLE_COMMIT


class BrowserGymAdapter:
    """Run TraceGuard against the actual page set up and validated by a BrowserGym task."""

    @staticmethod
    def is_available() -> bool:
        try:
            _load_gym()
        except RuntimeError:
            return False
        return True

    async def run_task(self, task_id: str, runtime: TraceGuardRuntime) -> dict:
        gym = _load_gym()
        task_id = task_id.removeprefix("browsergym/")
        suite, _, _ = task_id.partition(".")
        if suite in {"miniwob", "workarena"}:
            try:
                import_module(f"browsergym.{suite}")
            except ImportError as exc:
                raise RuntimeError(_INSTALL) from exc

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        # BrowserGym tasks use Playwright's synchronous API. Keep their browser and task
        # objects on one worker, and attach TraceGuard to the same live page over CDP.
        resources = ExitStack()

        def start():
            env = gym.make(f"browsergym/{task_id}")
            resources.callback(env.close)
            entry = env.unwrapped
            task = entry.task_entrypoint(seed=0, **entry.task_kwargs)
            playwright = resources.enter_context(sync_playwright())
            browser = playwright.chromium.launch(
                headless=True, args=[f"--remote-debugging-port={port}", "--remote-debugging-address=127.0.0.1"],
            )
            resources.callback(browser.close)
            context = browser.new_context(
                viewport=task.viewport, locale=task.locale, timezone_id=task.timezone_id,
            )
            context.set_default_timeout(task.timeout)
            resources.callback(context.close)
            page = context.new_page()
            resources.callback(task.teardown)
            goal, _ = task.setup(page)
            instruction = goal if isinstance(goal, str) else "\n".join(
                message["text"] for message in (goal or []) if message.get("type") == "text"
            )
            return task, page, page.url, instruction

        def validate(task, page, answer: str | None):
            chat = [{"role": "assistant", "message": answer, "timestamp": 0}] if answer else []
            return task.validate(page, chat)

        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as worker:
            try:
                task, sync_page, url, instruction = await loop.run_in_executor(worker, start)
                async with async_playwright() as playwright:
                    browser = await playwright.chromium.connect_over_cdp(
                        f"http://127.0.0.1:{port}", timeout=10_000,
                    )
                    page = next((p for ctx in browser.contexts for p in ctx.pages if p.url == url), None)
                    if page is None:
                        raise RuntimeError("The BrowserGym page was not exposed over CDP")
                    family = f"browsergym/{task_id}"
                    plan = runtime.plan_store.load_latest_plan(family)
                    if plan is not None and not plan.parameters:
                        execution = await runtime.execute_on_page(page, plan, url, {})
                        answer = None
                    else:
                        interpreter = Tier0Interpreter(
                            runtime.observer, runtime.vlm_client, runtime.trace_store,
                            action_gate=_require_read_or_reversible_action,
                        )
                        execution = await interpreter.run_on_page(page, instruction, family)
                        answer = execution.final_answer
                reward, terminated, message, info = await loop.run_in_executor(
                    worker, validate, task, sync_page, answer,
                )
                return {"task_id": task_id, "reward": float(reward), "terminated": bool(terminated),
                        "message": message, "info": info, "execution": execution}
            finally:
                await loop.run_in_executor(worker, resources.close)
