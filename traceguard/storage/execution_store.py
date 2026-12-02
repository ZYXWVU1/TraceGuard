import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from traceguard.schemas.execution import ExecutionResult


class ExecutionStore:
    def __init__(self, data_dir: Path | str = ".traceguard_data") -> None:
        self.data_dir = Path(data_dir).resolve()
        self.runs_dir = self.data_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "traceguard.db"
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS execution_runs (
                    run_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    task_family TEXT NOT NULL,
                    status TEXT NOT NULL,
                    llm_tokens_used INT NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    steps_executed INT NOT NULL,
                    steps_total INT NOT NULL,
                    deopt_reason TEXT,
                    json_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_execution_runs_family_created
                    ON execution_runs(task_family, created_at);
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def save_run(self, result: ExecutionResult) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", result.run_id):
            raise ValueError("Run ID must contain only letters, digits, underscores, and hyphens")
        json_path = self.runs_dir / f"{result.run_id}.json"
        payload = result.model_dump_json(indent=2).encode()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT json_path FROM execution_runs WHERE run_id = ?", (result.run_id,),
            ).fetchone()
            if existing is not None:
                if self._read_run(existing) == result:
                    return result.run_id
                raise ValueError(f"Run ID already exists: {result.run_id}")
            db.execute("""
                INSERT INTO execution_runs (
                    run_id, plan_id, task_family, status, llm_tokens_used, total_latency_ms,
                    steps_executed, steps_total, deopt_reason, json_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.run_id, result.plan_id, result.task_family, result.status.value,
                result.llm_tokens_used, result.total_latency_ms, result.steps_executed,
                result.steps_total, result.deopt_trigger.reason.value if result.deopt_trigger else None,
                json_path.relative_to(self.data_dir).as_posix(), result.started_at_iso,
            ))
            with NamedTemporaryFile(dir=self.runs_dir, delete=False) as temp:
                pending = Path(temp.name)
            try:
                pending.write_bytes(payload)
                pending.replace(json_path)
            finally:
                pending.unlink(missing_ok=True)
        return result.run_id

    def _read_run(self, row: sqlite3.Row) -> ExecutionResult:
        return ExecutionResult.model_validate_json((self.data_dir / row["json_path"]).read_bytes())

    def load_run(self, run_id: str) -> ExecutionResult:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT json_path FROM execution_runs WHERE run_id = ?", (run_id,),
            ).fetchone()
        if row is None:
            raise KeyError(run_id)
        return self._read_run(row)

    def list_runs(self, task_family: str | None = None, limit: int = 20) -> list[dict]:
        sql = "SELECT * FROM execution_runs"
        params: tuple = (limit,)
        if task_family is not None:
            sql += " WHERE task_family = ?"
            params = (task_family, limit)
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(
                sql + " ORDER BY created_at DESC, run_id DESC LIMIT ?", params,
            )]
