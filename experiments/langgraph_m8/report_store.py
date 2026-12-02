import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal
from uuid import uuid4

from .state import Draft


class IdempotencyConflict(ValueError):
    """The same task key already belongs to a different approved payload."""


class SQLiteReportStore:
    def __init__(self, path: Path):
        self.path = path

    def setup(self) -> None:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS reports (
                    task_key TEXT PRIMARY KEY NOT NULL,
                    report_id TEXT UNIQUE NOT NULL,
                    version INTEGER NOT NULL CHECK (version > 0),
                    payload TEXT NOT NULL
                )
            """)

    def save(self, key: str, topic: str, draft: Draft) -> tuple[str, Literal["inserted", "replayed"]]:
        payload = json.dumps({"topic": topic, **draft}, ensure_ascii=False, sort_keys=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            # 写锁覆盖查询和插入，同一键并发进入时只有一个调用能先提交。
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT report_id, payload FROM reports WHERE task_key = ?", (key,),
            ).fetchone()
            if existing is not None:
                report_id, saved_payload = existing
                if saved_payload != payload:
                    raise IdempotencyConflict("任务幂等键已用于另一份报告或版本")
                return report_id, "replayed"
            report_id = uuid4().hex
            connection.execute(
                "INSERT INTO reports (task_key, report_id, version, payload) VALUES (?, ?, ?, ?)",
                (key, report_id, draft["version"], payload),
            )
            return report_id, "inserted"

    def records(self) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            return [
                {**dict(row), "payload": json.loads(row["payload"])}
                for row in connection.execute("SELECT * FROM reports ORDER BY task_key")
            ]
