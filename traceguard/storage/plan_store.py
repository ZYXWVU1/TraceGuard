import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from traceguard.schemas.execution import LocatorAttempt
from traceguard.schemas.plan import CompiledPlan


class PlanVersionConflictError(ValueError):
    """Another compiled plan already owns this family version."""


def _plan_content(plan: CompiledPlan) -> dict:
    """Compare compiled identity independently of runtime patches and counters."""
    content = plan.model_dump(
        exclude={"created_at_iso", "transient_blockers", "deopt_count", "is_invalidated"},
    )
    for step in content["steps"]:
        step.pop("branches")
        locators = step["polymorphic_locators"]
        for locator in locators:
            for field in ("rank", "hit_count", "fail_count"):
                del locator[field]
        locators.sort(key=lambda locator: (locator["strategy"], locator["expr"]))
    return content


def _same_compilation(stored: CompiledPlan, supplied: CompiledPlan) -> bool:
    current, original = _plan_content(stored), _plan_content(supplied)
    if current == original:
        return True
    if not stored.deopt_count or len(current["steps"]) != len(original["steps"]):
        return False
    for current_step, original_step in zip(current["steps"], original["steps"], strict=True):
        cached_locators = current_step.pop("polymorphic_locators")
        original_locators = original_step.pop("polymorphic_locators")
        if any(locator not in cached_locators for locator in original_locators):
            return False
    return current == original


class PlanStore:
    def __init__(self, data_dir: Path | str = ".traceguard_data") -> None:
        self.data_dir = Path(data_dir).resolve()
        self.plans_dir = self.data_dir / "plans"
        self.plans_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "traceguard.db"
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS compiled_plans (
                    plan_id TEXT PRIMARY KEY,
                    task_family TEXT NOT NULL,
                    version INT NOT NULL,
                    step_count INT,
                    semantic_guard_count INT,
                    source_trace_count INT,
                    json_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ix_compiled_plans_family_version
                    ON compiled_plans(task_family, version);
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def next_version(self, task_family: str) -> int:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM compiled_plans WHERE task_family = ?",
                (task_family,),
            ).fetchone()
        return row[0]

    def save_plan(self, plan: CompiledPlan) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", plan.plan_id):
            raise ValueError("Plan ID must contain only letters, digits, underscores, and hyphens")
        json_path = self.plans_dir / f"{plan.plan_id}.json"
        payload = plan.model_dump_json(indent=2).encode()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT json_path FROM compiled_plans WHERE plan_id = ?", (plan.plan_id,),
            ).fetchone()
            if existing is not None:
                stored = self._read_plan(existing)
                if _same_compilation(stored, plan):
                    return plan.plan_id
                raise ValueError(f"Plan ID already exists: {plan.plan_id}")

            try:
                db.execute("""
                    INSERT INTO compiled_plans (
                        plan_id, task_family, version, step_count, semantic_guard_count,
                        source_trace_count, json_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    plan.plan_id, plan.task_family, plan.version, len(plan.steps),
                    plan.stats.semantic_guards_mined, len(plan.source_trace_ids),
                    json_path.relative_to(self.data_dir).as_posix(), plan.created_at_iso,
                ))
            except sqlite3.IntegrityError as exc:
                raise PlanVersionConflictError(
                    f"Plan version {plan.version} already exists for {plan.task_family!r}"
                ) from exc

            # SQLite makes the index visible only after the full JSON file has landed.
            self._write_plan(json_path, payload)
        return plan.plan_id

    @staticmethod
    def _write_plan(json_path: Path, payload: bytes) -> None:
        with NamedTemporaryFile(dir=json_path.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            pending.write_bytes(payload)
            pending.replace(json_path)
        finally:
            pending.unlink(missing_ok=True)

    def update_plan_in_place(
        self, plan: CompiledPlan, *,
        locator_attempts: dict[int, list[LocatorAttempt]] | None = None,
        mutate: Callable[[CompiledPlan], None] | None = None,
    ) -> None:
        """Replace an existing version, optionally merging fresh runtime attempts under lock."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT json_path, task_family, version FROM compiled_plans WHERE plan_id = ?",
                (plan.plan_id,),
            ).fetchone()
            if row is None:
                raise KeyError(plan.plan_id)
            if (row["task_family"], row["version"]) != (plan.task_family, plan.version):
                raise ValueError(f"Stored plan identity differs from {plan.plan_id!r}")
            if locator_attempts is not None or mutate is not None:
                # A concurrent run may have saved attempts since this caller loaded the plan.
                plan = self._read_plan(row)
            if locator_attempts is not None:
                from traceguard.runtime.locator_resolver import update_locator_cache

                for step in plan.steps:
                    if step.step_index in locator_attempts:
                        update_locator_cache(step, locator_attempts[step.step_index])
            if mutate is not None:
                mutate(plan)
            self._write_plan(
                self.data_dir / row["json_path"], plan.model_dump_json(indent=2).encode(),
            )

    def _read_plan(self, row: sqlite3.Row) -> CompiledPlan:
        path = self.data_dir / row["json_path"]
        return CompiledPlan.model_validate_json(path.read_bytes())

    def load_plan(self, plan_id: str) -> CompiledPlan:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT json_path FROM compiled_plans WHERE plan_id = ?", (plan_id,),
            ).fetchone()
        if row is None:
            raise KeyError(plan_id)
        return self._read_plan(row)

    def load_latest_plan(
        self, task_family: str, include_invalidated: bool = False,
    ) -> CompiledPlan | None:
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT json_path FROM compiled_plans WHERE task_family = ?
                ORDER BY version DESC
            """, (task_family,))
            for row in rows:
                plan = self._read_plan(row)
                if include_invalidated or not plan.is_invalidated:
                    return plan
        return None

    def list_plans(self, task_family: str | None = None, limit: int = 20) -> list[dict]:
        query = "SELECT * FROM compiled_plans"
        params: tuple = (limit,)
        if task_family is not None:
            query += " WHERE task_family = ?"
            params = (task_family, limit)
        with closing(self._connect()) as db:
            return [
                dict(row) for row in db.execute(
                    query + " ORDER BY created_at DESC, version DESC, plan_id DESC LIMIT ?", params,
                )
            ]
