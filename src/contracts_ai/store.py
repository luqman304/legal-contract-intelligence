"""Contracts, findings and the review trail in SQLite. Everything about a contract is deleted after retention."""

import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

SCHEMA = """
create table if not exists contracts (
  id text primary key, created_at text not null, name text not null, language text not null, text text not null,
  status text not null, error text, rejected integer not null default 0, analysis_cost real not null default 0
);
create table if not exists findings (
  id integer primary key, contract_id text not null, body text not null, status text not null default 'pending'
);
create table if not exists events (
  id integer primary key, contract_id text not null, at text not null, action text not null, detail text not null
);
create table if not exists spending (at text not null, client text not null, usd real not null);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _run(self, sql: str, *args: object) -> list[dict]:
        with self._lock, self._db:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)

    def log(self, contract_id: str, action: str, detail: str = "") -> None:
        self._run("insert into events (contract_id, at, action, detail) values (?, ?, ?, ?)",
                  contract_id, self._now().isoformat(timespec="seconds"), action, detail)

    def add_contract(self, contract_id: str, name: str, language: str, text: str) -> None:
        self._run("insert into contracts (id, created_at, name, language, text, status) values (?, ?, ?, ?, ?, 'new')",
                  contract_id, self._now().isoformat(), name, language, text)
        self.log(contract_id, "uploaded", name)

    def contract(self, contract_id: str) -> dict | None:
        return next(iter(self._run("select * from contracts where id = ?", contract_id)), None)

    def contract_ids(self) -> list[str]:
        return [r["id"] for r in self._run("select id from contracts")]

    def set_status(self, contract_id: str, status: str, error: str | None = None) -> None:
        self._run("update contracts set status = ?, error = ? where id = ?", status, error, contract_id)

    def begin_analysis(self, contract_id: str) -> bool:
        """Atomically claim a contract so that two clicks cannot start two paid analyses."""
        return bool(self._run(
            "update contracts set status = 'analysing', error = null where id = ? and status in ('new', 'failed') "
            "returning id", contract_id))

    def save_analysis(self, contract_id: str, findings: list[dict], rejected: int, cost: float) -> None:
        for finding in findings:
            self._run("insert into findings (contract_id, body) values (?, ?)", contract_id,
                      json.dumps(finding, ensure_ascii=False))
        self._run("update contracts set status = 'analysed', rejected = ?, analysis_cost = ? where id = ?",
                  rejected, cost, contract_id)
        self.log(contract_id, "analysed", f"{len(findings)} drafts, {rejected} without a verifiable quote dropped")

    def findings(self, contract_id: str) -> list[dict]:
        rows = self._run("select * from findings where contract_id = ? order by id", contract_id)
        return [{**json.loads(r["body"]), "id": r["id"], "status": r["status"]} for r in rows]

    def review(self, contract_id: str, finding_id: int, status: str, reviewer: str, summary: str | None) -> bool:
        current = next((f for f in self.findings(contract_id) if f["id"] == finding_id), None)
        if current is None:
            return False
        before = current["summary"]
        body = {k: v for k, v in current.items() if k not in ("id", "status")}
        if summary is not None:
            body["summary"] = summary
        self._run("update findings set status = ?, body = ? where id = ?", status,
                  json.dumps(body, ensure_ascii=False), finding_id)
        changed = f' | "{before}" -> "{summary}"' if summary is not None and summary != before else ""
        self.log(contract_id, status, f"finding {finding_id} by {reviewer}{changed}")
        return True

    def events(self, contract_id: str) -> list[dict]:
        return self._run("select at, action, detail from events where contract_id = ? order by id", contract_id)

    def delete(self, contract_id: str) -> None:
        for table, column in (("findings", "contract_id"), ("events", "contract_id"), ("contracts", "id")):
            self._run(f"delete from {table} where {column} = ?", contract_id)

    def expired(self, hours: int) -> list[str]:
        limit = (self._now() - timedelta(hours=hours)).isoformat()
        return [r["id"] for r in self._run("select id from contracts where created_at < ?", limit)]

    def record_call(self, client: str, usd: float) -> None:
        self._run("insert into spending values (?, ?, ?)", self._now().isoformat(), client, usd)

    def calls_last_hour(self, client: str) -> int:
        since = (self._now() - timedelta(hours=1)).isoformat()
        return self._run("select count(*) as n from spending where client = ? and at > ?", client, since)[0]["n"]

    def spent_today(self) -> float:
        since = self._now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        return self._run("select coalesce(sum(usd), 0) as s from spending where at >= ?", since)[0]["s"]
