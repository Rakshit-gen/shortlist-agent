"""SQLite run store. One JSON document per run, optimistic locking by version,
plus an idempotency table so retried POSTs return the first response."""
import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager

from .profiles import ROOT


class Conflict(Exception):
    pass


class Store:
    def __init__(self, path=None):
        self.path = str(path or os.environ.get("DB_PATH") or ROOT / "data" / "runs.db")
        with self._conn() as c:
            c.execute("create table if not exists runs (id text primary key, state text, version int, updated real)")
            c.execute("create table if not exists idem (key text primary key, response text, created real)")

    @contextmanager
    def _conn(self):
        # one short-lived connection per operation, committed and closed every time
        with closing(sqlite3.connect(self.path, timeout=10)) as c:
            c.execute("pragma journal_mode=wal")
            with c:
                yield c

    def create(self, state):
        state["version"] = 1
        with self._conn() as c:
            c.execute("insert into runs values (?,?,?,?)", (state["id"], json.dumps(state), 1, time.time()))
        return state

    def get(self, run_id):
        with self._conn() as c:
            row = c.execute("select state from runs where id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, state):
        """Save if nobody else saved since we read. Raises Conflict otherwise."""
        old = state["version"]
        state["version"] = old + 1
        with self._conn() as c:
            n = c.execute("update runs set state=?, version=?, updated=? where id=? and version=?",
                          (json.dumps(state), old + 1, time.time(), state["id"], old)).rowcount
        if n != 1:
            state["version"] = old
            raise Conflict(state["id"])
        return state

    def idem_get(self, key):
        with self._conn() as c:
            row = c.execute("select response from idem where key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def idem_put(self, key, response):
        with self._conn() as c:
            c.execute("insert or ignore into idem values (?,?,?)", (key, json.dumps(response), time.time()))
