import json

import pytest
from fastapi.testclient import TestClient

from agent import api
from agent.store import Store
from agent.tools import LocalTools, ToolError

from .conftest import LABELS


@pytest.fixture
def client(profiles, tmp_path):
    def make():
        store = Store(tmp_path / "runs.db")
        api.svc = api.Service(store=store, tools=LocalTools(profiles=profiles, store=store))
        return TestClient(api.app)
    yield make
    api.svc = None


def test_vague_brief_full_flow_with_state_across_requests(client):
    c = client()
    r = c.post("/runs", json={"brief_id": "b2_vague"}).json()
    rid = r["id"]
    assert r["status"] == "needs_clarification" and r["spec"]["questions"][0]["blocking"]

    c = client()  # a fresh service instance: state must come from the store
    r = c.post(f"/runs/{rid}/clarify", json={"answers": {"q_role": LABELS["b2_vague"]["clarified"]}}).json()
    assert r["status"] == "awaiting_approval"
    res = c.get(f"/runs/{rid}/results").json()
    assert res["result"]["qualified"] and res["saved"] is None

    r = c.post(f"/runs/{rid}/approve", json={"approved_by": "test-recruiter"}).json()
    assert r["status"] == "approved" and r["saved"].endswith(f"{rid}.json")
    saved = json.loads((api.ROOT / r["saved"]).read_text())
    assert [x["profile_id"] for x in saved["shortlist"]] == [x["profile_id"] for x in res["result"]["qualified"]]
    (api.ROOT / r["saved"]).unlink()


def test_save_is_refused_until_a_human_approves(client):
    c = client()
    rid = c.post("/runs", json={"brief_id": "b1_clear"}).json()["id"]
    with pytest.raises(ToolError, match="must approve"):
        api.svc.tools.save_shortlist(rid)


def test_must_have_change_waits_for_approval(client):
    c = client()
    rid = c.post("/runs", json={"brief_id": "b4_hard"}).json()["id"]
    r = c.post(f"/runs/{rid}/refine", json={"requirement_changes": [{"requirement_id": "skill:rust", "any_of": ["rust", "cpp"]}]}).json()
    assert r["status"] == "needs_approval"
    chg = [x for x in r["pending_changes"] if x["status"] == "pending"][0]
    assert "skill:rust" in {q["id"] for q in r["spec"]["requirements"] if q["strength"] == "must"}
    assert c.post(f"/runs/{rid}/approve", json={}).status_code == 409  # cannot approve the shortlist with a pending change
    r = c.post(f"/runs/{rid}/approve", json={"change_id": chg["id"]}).json()
    musts = {q["id"] for q in r["spec"]["requirements"] if q["strength"] == "must"}
    assert "skill:cpp|rust" in musts and "skill:rust" not in musts
    assert r["status"] == "awaiting_approval"


def test_rejected_change_is_not_applied(client):
    c = client()
    rid = c.post("/runs", json={"brief_id": "b5_transferable"}).json()["id"]
    r = c.post(f"/runs/{rid}/clarify", json={"answers": {"q_learnable_kubernetes": "Kubernetes can be learned on the job."}}).json()
    chg = [x for x in r["pending_changes"] if x["status"] == "pending"][0]
    r = c.post(f"/runs/{rid}/reject", json={"change_id": chg["id"]}).json()
    assert "skill:kubernetes" in {q["id"] for q in r["spec"]["requirements"] if q["strength"] == "must"}


def test_duplicate_requests_are_idempotent(client):
    c = client()
    h = {"Idempotency-Key": "abc-123"}
    a = c.post("/runs", json={"brief_id": "b1_clear"}, headers=h).json()
    b = c.post("/runs", json={"brief_id": "b1_clear"}, headers=h).json()
    assert a["id"] == b["id"] and b.get("idempotent_replay")
    r1 = c.post(f"/runs/{a['id']}/approve", json={}).json()
    r2 = c.post(f"/runs/{a['id']}/approve", json={}).json()  # approving twice is harmless
    assert r1["status"] == r2["status"] == "approved" and r1["saved"] == r2["saved"]
    (api.ROOT / r1["saved"]).unlink()


def test_bad_input_and_unknown_runs(client):
    c = client()
    assert c.post("/runs", json={"brief_text": ""}).status_code == 422
    assert c.post("/runs", json={"brief_text": "x" * 5000}).status_code == 422
    assert c.get("/runs/run_nope").status_code == 404
    assert c.post("/runs/run_nope/approve", json={}).status_code == 404


def test_reject_then_refine_then_trace(client):
    c = client()
    rid = c.post("/runs", json={"brief_id": "b3_complex"}).json()["id"]
    assert c.post(f"/runs/{rid}/reject", json={"reason": "want more options"}).json()["status"] == "rejected"
    r = c.post(f"/runs/{rid}/refine", json={"feedback": [{"type": "boost_preference", "requirement_id": "skill:recommender", "weight": 2}]}).json()
    assert r["status"] == "awaiting_approval" and "diff" in r
    t = c.get(f"/runs/{rid}/trace").json()
    types = {e["type"] for e in t["events"]}
    assert {"decision", "tool_call", "human", "observation"} <= types
    assert all("ms" in e for e in t["events"]) and t["usage"]["tool_calls"] > 0
    assert not any("chain" in json.dumps(e).lower() for e in t["events"])


def test_callers_cannot_raise_the_budget(client):
    from agent.agent import LIMITS
    c = client()
    rid = c.post("/runs", json={"brief_id": "b1_clear", "limits": {"max_usd": 1000, "max_llm_calls": 500, "max_steps": 2, "target": "x"}}).json()["id"]
    lim = c.get(f"/runs/{rid}").json()["limits"]
    assert lim["max_usd"] == LIMITS["max_usd"] and lim["max_llm_calls"] == LIMITS["max_llm_calls"] and lim["max_steps"] == 2


@pytest.mark.parametrize("path,body", [
    ("clarify", {"answers": {"q_role": 5}}),
    ("refine", {"feedback": "kafka shallow"}),
    ("refine", {"feedback": ["x", 3]}),
    ("refine", {"feedback": [{"type": "boost_preference", "requirement_id": "skill:distributed_systems", "weight": "lots"}]}),
    ("refine", {"feedback": [{"type": "require_depth", "requirement_id": "skill:kafka", "min_strong": None}]}),
    ("refine", {"requirement_changes": [{"requirement_id": "skill:kafka", "any_of": "kafka"}]}),
    ("refine", {"requirement_changes": ["x"]}),
    ("refine", {"requirement_changes": [{"requirement_id": "skill:nope", "strength": "prefer"}]}),
])
def test_malformed_input_is_a_422_not_a_crash(client, path, body):
    c = client()
    rid = c.post("/runs", json={"brief_id": "b1_clear"}).json()["id"]
    r = c.post(f"/runs/{rid}/{path}", json=body)
    assert r.status_code == 422, r.text
    assert c.get(f"/runs/{rid}").json()["status"] == "awaiting_approval"  # nothing was half-applied


def test_promoting_a_preference_to_must_needs_approval(client):
    c = client()
    rid = c.post("/runs", json={"brief_id": "b1_clear"}).json()["id"]
    r = c.post(f"/runs/{rid}/refine", json={"requirement_changes": [{"requirement_id": "skill:distributed_systems", "strength": "must"}]}).json()
    assert r["status"] == "needs_approval"
    assert "skill:distributed_systems" not in {q["id"] for q in r["spec"]["requirements"] if q["strength"] == "must"}


def test_gates_refuse_out_of_order_actions(client):
    c = client()
    vague = c.post("/runs", json={"brief_id": "b2_vague"}).json()["id"]
    assert c.post(f"/runs/{vague}/reject", json={}).status_code == 409       # nothing to reject yet
    assert c.post(f"/runs/{vague}/scenarios").status_code == 409
    empty = c.post("/runs", json={"brief_text": "Rust and Tableau engineer in Chennai, 15+ years."}).json()
    assert empty["status"] == "awaiting_approval" and not empty["result"]["qualified"]
    assert c.post(f"/runs/{empty['id']}/approve", json={}).status_code == 409  # nothing to approve
    rid = c.post("/runs", json={"brief_id": "b4_hard"}).json()["id"]
    r = c.post(f"/runs/{rid}/refine", json={"requirement_changes": [{"requirement_id": "skill:rust", "any_of": ["rust", "cpp"]}]}).json()
    chg = [x for x in r["pending_changes"] if x["status"] == "pending"][0]["id"]
    c.post(f"/runs/{rid}/reject", json={"change_id": chg})
    saved = c.post(f"/runs/{rid}/approve", json={}).json()["saved"]
    assert c.post(f"/runs/{rid}/approve", json={"change_id": chg}).status_code == 409  # no edits after approval
    (api.ROOT / saved).unlink()


def test_idempotency_key_reuse_with_other_body_is_rejected(client):
    c = client()
    c.post("/runs", json={"brief_id": "b1_clear"}, headers={"Idempotency-Key": "k1"})
    assert c.post("/runs", json={"brief_id": "b4_hard"}, headers={"Idempotency-Key": "k1"}).status_code == 422


def test_concurrent_duplicates_create_one_run(client):
    from concurrent.futures import ThreadPoolExecutor
    c = client()
    with ThreadPoolExecutor(4) as ex:
        ids = list(ex.map(lambda _: c.post("/runs", json={"brief_id": "b1_clear"}, headers={"Idempotency-Key": "same"}).json()["id"], range(4)))
    assert len(set(ids)) == 1
