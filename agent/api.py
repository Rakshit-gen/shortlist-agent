"""HTTP API. Run: uvicorn agent.api:app --port 8000

Every POST accepts an Idempotency-Key header; a repeat with the same key returns
the first response without doing the work again. State lives in SQLite, so a
run can be picked up by any request (or process) after a human acts on it.
"""
import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .agent import LIMITS, Agent, Run, new_state
from .llm import LLM, load_dotenv
from .profiles import ROOT
from .store import Conflict, Store
from .tools import LocalTools, McpTools

load_dotenv(ROOT / ".env")
_locks, _locks_guard = {}, threading.Lock()


def _lock(run_id):
    with _locks_guard:
        return _locks.setdefault(run_id, threading.Lock())


class Service:
    def __init__(self, store=None, tools=None, llm=None):
        self.store = store or Store()
        self.tools = tools or (McpTools() if os.environ.get("TOOLS") == "mcp" else LocalTools(store=self.store))
        self.agent = Agent(self.tools, llm if llm is not None else LLM())


svc = None


def service():
    global svc
    if svc is None:
        svc = Service()
    return svc


@asynccontextmanager
async def lifespan(app):
    yield
    if svc is not None:
        svc.tools.close()


app = FastAPI(title="shortlist-agent", lifespan=lifespan)


@app.exception_handler(ValueError)
def bad_input(request: Request, exc: ValueError):
    # the agent raises ValueError for invalid feedback or requirement changes
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def public(state):
    return {k: v for k, v in state.items() if not k.startswith("_") and k not in ("trace", "assessed")}


def idempotent(key, route, body, fn):
    """Same key + same body returns the first response. Same key + different body is
    a client bug, so it gets a 422 instead of silently replaying something else.
    A per-key lock makes concurrent duplicates wait for the first instead of racing."""
    if not key:
        return fn()
    if len(key) > 200:
        raise HTTPException(422, "Idempotency-Key is too long")
    k = f"{route}:{key}"
    fp = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    with _lock("idem:" + k):
        hit = service().store.idem_get(k)
        if hit is not None:
            if hit.get("_fp") != fp:
                raise HTTPException(422, "Idempotency-Key was already used with a different request body")
            return {**hit["response"], "idempotent_replay": True}
        resp = fn()
        service().store.idem_put(k, {"_fp": fp, "response": resp})
        return resp


def mutate(run_id, fn):
    """Load, change and save a run under a per-run lock; 409 if another writer won."""
    s = service()
    with _lock(run_id):
        state = s.store.get(run_id)
        if state is None:
            raise HTTPException(404, f"no run {run_id}")
        t0 = time.perf_counter()
        out = fn(state)
        state["usage"]["ms"] = round(state["usage"]["ms"] + (time.perf_counter() - t0) * 1000, 2)
        try:
            s.store.put(state)
        except Conflict:
            raise HTTPException(409, "run changed underneath this request, retry")
        return out if out is not None else public(state)


@app.post("/runs")
def start(body: dict = Body(...), idempotency_key: str | None = Header(None)):
    def work():
        text = body.get("brief_text")
        if not text and body.get("brief_id"):
            briefs = {b["id"]: b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text())}
            text = briefs.get(body["brief_id"])
        if not isinstance(body.get("limits") or {}, dict):
            raise HTTPException(422, "limits must be an object")
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise HTTPException(422, "brief_text (or a known brief_id) is required, max 4000 chars")
        policy = body.get("policy", "rules")
        if policy not in ("rules", "llm"):
            raise HTTPException(422, "policy must be rules or llm")
        # callers may tighten the budget, never raise it above the server defaults
        limits = {k: min(v, LIMITS[k]) for k, v in (body.get("limits") or {}).items()
                  if k in ("max_steps", "max_llm_calls", "max_tokens", "max_usd", "target") and isinstance(v, (int, float)) and v > 0}
        state = new_state(text, body.get("brief_id"), limits, policy)
        s = service()
        t0 = time.perf_counter()
        s.agent.start(state)
        state["usage"]["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        s.store.create(state)
        return public(state)
    return idempotent(idempotency_key, "start", body, work)


@app.get("/runs/{run_id}")
def inspect(run_id: str):
    state = service().store.get(run_id)
    if state is None:
        raise HTTPException(404, f"no run {run_id}")
    return public(state)


@app.post("/runs/{run_id}/clarify")
def clarify(run_id: str, body: dict = Body(...), idempotency_key: str | None = Header(None)):
    answers = body.get("answers")
    vals = list(answers.values()) if isinstance(answers, dict) else [answers]
    if not answers or not isinstance(answers, (dict, str)) or not all(isinstance(v, str) and v.strip() for v in vals) \
            or sum(len(v) for v in vals) > 4000:
        raise HTTPException(422, "answers must be an object {question_id: text} or a string, max 4000 chars")

    def fn(state):
        if state["status"] not in ("needs_clarification", "awaiting_approval", "needs_approval"):
            raise HTTPException(409, f"run is {state['status']}")
        service().agent.clarify(state, answers)
    return idempotent(idempotency_key, f"clarify:{run_id}", body, lambda: mutate(run_id, fn))


@app.post("/runs/{run_id}/refine")
def refine(run_id: str, body: dict = Body(...), idempotency_key: str | None = Header(None)):
    for k in ("feedback", "requirement_changes"):
        if not isinstance(body.get(k) or [], list):
            raise HTTPException(422, f"{k} must be a list")
    if not body.get("feedback") and not body.get("requirement_changes"):
        raise HTTPException(422, "send feedback and/or requirement_changes")

    def fn(state):
        if state["status"] not in ("awaiting_approval", "rejected", "needs_approval"):
            raise HTTPException(409, f"run is {state['status']}; refine after results exist")
        _, diff = service().agent.refine(state, body.get("feedback") or [], body.get("requirement_changes") or [])
        return {**public(state), "diff": diff}
    return idempotent(idempotency_key, f"refine:{run_id}", body, lambda: mutate(run_id, fn))


@app.post("/runs/{run_id}/scenarios")
def scenarios(run_id: str, idempotency_key: str | None = Header(None)):
    def fn(state):
        if not state.get("result") or state["status"] not in ("awaiting_approval", "needs_approval", "rejected"):
            raise HTTPException(409, f"run is {state['status']}; compare scenarios once results exist")
        return service().agent.scenarios(state)
    return idempotent(idempotency_key, f"scenarios:{run_id}", {}, lambda: mutate(run_id, fn))


@app.post("/runs/{run_id}/approve")
def approve(run_id: str, body: dict = Body(default={}), idempotency_key: str | None = Header(None)):
    """With change_id: approve a requirement change. Without: approve and save the shortlist."""
    s = service()

    def fn(state):
        if body.get("change_id"):
            if state["status"] == "approved":
                raise HTTPException(409, "shortlist already approved and saved; start a new run to change requirements")
            try:
                s.agent.decide_change(state, body["change_id"], True)
            except KeyError:
                raise HTTPException(404, f"no change {body['change_id']}")
            return None
        if state["status"] == "approved":
            return None  # already approved: no-op
        if state["status"] != "awaiting_approval" or s.agent.pending(state):
            raise HTTPException(409, f"run is {state['status']}; resolve pending changes first")
        if not state["result"]["qualified"]:
            raise HTTPException(409, "no qualified candidates to approve; refine the run or compare scenarios")
        state["status"], state["approved_at"] = "approved", time.strftime("%Y-%m-%dT%H:%M:%S")
        state["approved_by"] = body.get("approved_by", "recruiter")
        Run(state).event("human", "approve_shortlist", input=state["approved_by"])
        return None

    out = idempotent(idempotency_key, f"approve:{run_id}", body, lambda: mutate(run_id, fn))
    if not body.get("change_id"):
        def save(state):  # separate write: the save tool re-reads the approval from the store
            if state.get("saved"):
                return None
            run = Run(state)
            try:
                state["saved"] = s.agent.call(run, "save_shortlist", run_id=run_id)["saved"]
            except Exception as e:
                state["errors"].append({"tool": "save_shortlist", "error": str(e)[:200]})
        out = mutate(run_id, save)
    return out


@app.post("/runs/{run_id}/reject")
def reject(run_id: str, body: dict = Body(default={}), idempotency_key: str | None = Header(None)):
    def fn(state):
        if body.get("change_id"):
            if state["status"] == "approved":
                raise HTTPException(409, "shortlist already approved")
            try:
                service().agent.decide_change(state, body["change_id"], False)
            except KeyError:
                raise HTTPException(404, f"no change {body['change_id']}")
            return None
        if state["status"] not in ("awaiting_approval", "needs_approval"):
            raise HTTPException(409, f"run is {state['status']}; nothing to reject yet")
        state["status"] = "rejected"
        Run(state).event("human", "reject_shortlist", input=body.get("reason"))
    return idempotent(idempotency_key, f"reject:{run_id}", body, lambda: mutate(run_id, fn))


@app.get("/runs/{run_id}/results")
def results(run_id: str):
    state = service().store.get(run_id)
    if state is None:
        raise HTTPException(404, f"no run {run_id}")
    return {"status": state["status"], "result": state["result"], "scenarios": state.get("scenarios"),
            "feedback_diffs": state.get("feedback_diffs", []), "saved": state.get("saved"), "usage": state["usage"]}


@app.get("/runs/{run_id}/trace")
def trace(run_id: str):
    state = service().store.get(run_id)
    if state is None:
        raise HTTPException(404, f"no run {run_id}")
    return {"run_id": run_id, "usage": state["usage"], "events": state["trace"]}
