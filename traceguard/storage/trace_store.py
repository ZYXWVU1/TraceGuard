import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from traceguard.schemas.telemetry import RawTrace, TraceStatus


class TraceStore:
    def __init__(self, data_dir: Path | str = ".traceguard_data") -> None:
        self.data_dir = Path(data_dir).resolve()
        self.traces_dir = self.data_dir / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "traceguard.db"
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS raw_traces (
                    trace_id TEXT PRIMARY KEY,
                    task_family TEXT,
                    task_params_json TEXT,
                    instruction TEXT,
                    start_url TEXT,
                    vlm_backend TEXT,
                    status TEXT,
                    step_count INT,
                    total_latency_ms REAL,
                    total_tokens INT,
                    json_path TEXT,
                    created_at TEXT
                );
                CREATE INDEX IF NOT EXISTS ix_raw_traces_task_family ON raw_traces(task_family);
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def save_trace(self, trace: RawTrace) -> str:
        payload = trace.model_dump_json(indent=2).encode()
        # Immutable JSON lets a reader use its index result while another writer saves an update.
        json_path = self.traces_dir / f"{sha256(payload).hexdigest()}.json"
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not json_path.exists():
                with NamedTemporaryFile(dir=self.traces_dir, delete=False) as temp:
                    pending = Path(temp.name)
                try:
                    pending.write_bytes(payload)
                    pending.replace(json_path)
                finally:
                    pending.unlink(missing_ok=True)
            db.execute("""
                INSERT OR REPLACE INTO raw_traces (
                    trace_id, task_family, task_params_json, instruction, start_url,
                    vlm_backend, status, step_count, total_latency_ms, total_tokens,
                    json_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trace.trace_id, trace.task_family, json.dumps(trace.task_params, sort_keys=True),
                trace.instruction, trace.start_url, trace.vlm_backend, trace.status.value,
                len(trace.steps), trace.total_latency_ms,
                trace.total_prompt_tokens + trace.total_completion_tokens,
                json_path.relative_to(self.data_dir).as_posix(), trace.started_at_iso,
            ))
        return trace.trace_id

    def _read_trace(self, row: sqlite3.Row) -> RawTrace:
        return RawTrace.model_validate_json((self.data_dir / row["json_path"]).read_bytes())

    def load_trace(self, trace_id: str) -> RawTrace:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT json_path FROM raw_traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        if row is None:
            raise KeyError(trace_id)
        return self._read_trace(row)

    def list_traces(self, limit: int = 20, task_family: str | None = None) -> list[dict]:
        query = "SELECT * FROM raw_traces"
        params: tuple = (limit,)
        if task_family is not None:
            query += " WHERE task_family = ?"
            params = (task_family, limit)
        with closing(self._connect()) as db:
            return [
                dict(row) for row in db.execute(
                    query + " ORDER BY created_at DESC, trace_id DESC LIMIT ?", params
                )
            ]

    def load_traces_by_family(
        self, task_family: str, status: TraceStatus | None = TraceStatus.SUCCESS
    ) -> list[RawTrace]:
        query = "SELECT json_path FROM raw_traces WHERE task_family = ?"
        params: tuple = (task_family,)
        if status is not None:
            query += " AND status = ?"
            params = (task_family, status.value)
        with closing(self._connect()) as db:
            rows = db.execute(query + " ORDER BY created_at, trace_id", params).fetchall()
        return [self._read_trace(row) for row in rows]
