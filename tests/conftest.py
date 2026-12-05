import copy
import json
import os

import pytest

for k in list(os.environ):
    if k.startswith("LLM_"):
        del os.environ[k]  # tests never reach a paid API, whatever is in the shell

from agent import profiles as P  # noqa: E402
from agent.agent import Agent, new_state  # noqa: E402
from agent.store import Store  # noqa: E402
from agent.tools import LocalTools  # noqa: E402

ROOT = P.ROOT
BRIEFS = {b["id"]: b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text())}
LABELS = json.loads((ROOT / "data" / "labels.json").read_text())["briefs"]
RECORD = json.loads((ROOT / "data" / "gen_record.json").read_text())


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "runs.db"))
    for k in list(os.environ):
        if k.startswith("LLM_"):
            monkeypatch.delenv(k)


@pytest.fixture(scope="session")
def profiles():
    return P.load()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "runs.db")


@pytest.fixture
def tools(profiles, store):
    return LocalTools(profiles=profiles, store=store)


@pytest.fixture
def agent(tools):
    return Agent(tools)


def run_brief(agent, bid, **kw):
    s = new_state(BRIEFS[bid], bid, **kw)
    agent.start(s)
    if LABELS[bid]["clarified"]:
        agent.clarify(s, LABELS[bid]["clarified"])
        for c in agent.pending(s):
            agent.decide_change(s, c["id"], True)
    return s


def gold_must(bid, pid):
    import sys
    sys.path.insert(0, str(ROOT / "data"))
    import label
    return {r["id"]: label.status(RECORD[pid], r) for r in LABELS[bid]["requirements"] if r["strength"] == "must"}


def raw_profile(pid):
    return next(p for p in json.loads((ROOT / "data" / "profiles.json").read_text()) if p["id"] == pid)


def clone(x):
    return copy.deepcopy(x)
