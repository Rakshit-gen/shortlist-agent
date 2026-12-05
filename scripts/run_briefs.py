"""Run all five briefs through the HTTP API with a scripted recruiter and save
everything to outputs/.

python scripts/run_briefs.py                      # in-process (no server needed)
python scripts/run_briefs.py --base http://127.0.0.1:8000
python scripts/run_briefs.py --policy llm         # LLM planner (needs LLM_ENABLED=1)

Also writes outputs/failure_recovery.json: a run with a failing search, an
unreadable profile and a model that returns garbage, to show the agent recovers.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
LABELS = json.loads((ROOT / "data" / "labels.json").read_text())["briefs"]

# What the simulated recruiter does after the first results, per brief.
SCRIPT = {
    "b1_clear": {"feedback": lambda r: [{"profile_id": r["result"]["qualified"][0]["profile_id"], "verdict": "reject",
                                         "text": "Kafka work looks shallow, only one project. Prefer people with product company backgrounds."}],
                 "feedback_change_decision": "approve"},
    "b2_vague": {"clarify": {"q_role": LABELS["b2_vague"]["clarified"]},
                 "feedback": lambda r: [{"profile_id": r["result"]["qualified"][0]["profile_id"], "verdict": "reject",
                                         "text": "Python looks light, mostly notebooks. We also value Tableau more than I said."}],
                 "feedback_change_decision": "reject"},
    "b3_complex": {"feedback": lambda r: [{"type": "boost_preference", "requirement_id": "skill:recommender", "weight": 2.0}]},
    "b4_hard": {"scenarios": True,
                "change": {"requirement_id": "skill:rust", "any_of": ["rust", "cpp", "c"]}, "change_decision": "reject"},
    "b5_transferable": {"clarify": {"q_learnable_kubernetes": LABELS["b5_transferable"]["clarified"]}, "approve_changes": True},
}


class Http:
    def __init__(self, base):
        if base:
            import httpx
            self.c = httpx.Client(base_url=base, timeout=120)
        else:
            from fastapi.testclient import TestClient
            from agent import api
            self.c = TestClient(api.app)

    def post(self, path, body=None, key=None):
        r = self.c.post(path, json=body or {}, headers={"Idempotency-Key": key} if key else {})
        r.raise_for_status()
        return r.json()

    def get(self, path):
        r = self.c.get(path)
        r.raise_for_status()
        return r.json()


def slim(run):
    keep = ("id", "status", "spec", "pending_changes", "strategy_changes", "searches", "stop_reason", "usage", "errors")
    return {k: run.get(k) for k in keep}


def run_one(h, bid, policy):
    s = SCRIPT[bid]
    log = {"brief_id": bid, "steps": []}
    r = h.post("/runs", {"brief_id": bid, "policy": policy}, key=f"demo-{bid}-{policy}")
    rid = r["id"]
    log["steps"].append({"action": "start", "status": r["status"], "questions": r["spec"]["questions"],
                         "requirements": r["spec"]["requirements"], "inferred": r["spec"]["inferred"], "unknowns": r["spec"]["unknowns"]})
    if "clarify" in s:
        r = h.post(f"/runs/{rid}/clarify", {"answers": s["clarify"]})
        log["steps"].append({"action": "clarify", "answers": s["clarify"], "status": r["status"],
                             "pending_changes": [c for c in r["pending_changes"] if c["status"] == "pending"]})
    if s.get("approve_changes"):
        for c in [c for c in r["pending_changes"] if c["status"] == "pending"]:
            r = h.post(f"/runs/{rid}/approve", {"change_id": c["id"]})
            log["steps"].append({"action": "approve_change", "change": c["summary"], "status": r["status"]})
    first = h.get(f"/runs/{rid}/results")
    log["steps"].append({"action": "first_results", "result": first["result"], "adaptation": slim(h.get(f"/runs/{rid}"))})
    if "feedback" in s:
        r = h.post(f"/runs/{rid}/refine", {"feedback": s["feedback"](first)})
        log["steps"].append({"action": "feedback", "input": s["feedback"](first), "diff": r["diff"], "status": r["status"]})
        for chg in r["diff"].get("needs_approval", []):
            d = s.get("feedback_change_decision", "reject")
            r = h.post(f"/runs/{rid}/{d}", {"change_id": chg["change_id"]})
            res = h.get(f"/runs/{rid}/results")
            log["steps"].append({"action": f"{d}_inferred_change", "change": chg["summary"], "status": r["status"],
                                 "qualified_after": [c["profile_id"] for c in res["result"]["qualified"]]})
    if s.get("scenarios"):
        sc = h.post(f"/runs/{rid}/scenarios")
        log["steps"].append({"action": "compare_scenarios", "scenarios": sc})
    if "change" in s:
        r = h.post(f"/runs/{rid}/refine", {"requirement_changes": [s["change"]]})
        chg = [c for c in r["pending_changes"] if c["status"] == "pending"][0]
        log["steps"].append({"action": "request_must_have_change", "change": chg["summary"], "status": r["status"]})
        r = h.post(f"/runs/{rid}/{s['change_decision']}", {"change_id": chg["id"]})
        log["steps"].append({"action": f"{s['change_decision']}_change", "status": r["status"],
                             "must_haves": [q["id"] for q in r["spec"]["requirements"] if q["strength"] == "must"]})
    r = h.post(f"/runs/{rid}/approve", {"approved_by": "scripted-recruiter"})
    log["steps"].append({"action": "approve_shortlist", "status": r["status"], "saved": r.get("saved")})
    final = h.get(f"/runs/{rid}/results")
    log["final"] = final
    trace = h.get(f"/runs/{rid}/trace")
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    (OUT / "traces" / f"{bid}.json").write_text(json.dumps(trace, indent=1))
    (OUT / f"{bid}.json").write_text(json.dumps(log, indent=1))
    q = final["result"]["qualified"]
    print(f"{bid:16s} status={r['status']:9s} qualified={len(q)} provisional={len(final['result']['provisional'])} "
          f"strategy_changes={len(h.get(f'/runs/{rid}')['strategy_changes'])} "
          f"steps={final['usage']['steps']} tool_calls={final['usage']['tool_calls']} llm_calls={final['usage']['llm_calls']}")


def failure_recovery():
    from agent.agent import Agent, new_state
    from agent.llm import ScriptedLLM
    from agent.tools import LocalTools

    class Flaky:
        def __init__(self, inner):
            self.inner, self.n = inner, 0

        def search_profiles(self, **kw):
            self.n += 1
            if self.n == 1:
                raise TimeoutError("search backend timed out")
            return self.inner.search_profiles(**kw)

        def read_profile(self, profile_id):
            if profile_id == "p071":
                raise ConnectionError("profile store unavailable")
            return self.inner.read_profile(profile_id)

    llm = ScriptedLLM(["{not json", "still not json", "nope"] + [{"action": "drop_all_filters"}] * 5)
    brief = next(b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text()) if b["id"] == "b4_hard")
    s = new_state(brief, "b4_hard", policy="llm")
    Agent(Flaky(LocalTools()), llm).start(s)
    keep = [e for e in s["trace"] if e["type"] in ("tool_error", "policy_fallback", "llm_call", "decision")]
    (OUT / "failure_recovery.json").write_text(json.dumps({
        "what_was_injected": ["first search times out", "profile p071 cannot be read",
                              "model returns malformed JSON for the brief parse", "model proposes an action that does not exist"],
        "parser_used": s["spec"]["parser"], "status": s["status"], "errors": s["errors"],
        "qualified": [c["profile_id"] for c in s["result"]["qualified"]],
        "provisional": [c["profile_id"] for c in s["result"]["provisional"]],
        "trace_excerpt": keep[:40]}, indent=1))
    print(f"failure_recovery  status={s['status']} parser={s['spec']['parser']} errors={len(s['errors'])} "
          f"fallbacks={sum(e['type'] == 'policy_fallback' for e in s['trace'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--policy", default="rules", choices=["rules", "llm"])
    a = ap.parse_args()
    global OUT
    if a.policy == "llm":
        OUT = OUT / "llm_policy"
    OUT.mkdir(parents=True, exist_ok=True)
    h = Http(a.base)
    for bid in SCRIPT:
        run_one(h, bid, a.policy)
    if a.policy == "rules":
        failure_recovery()


if __name__ == "__main__":
    main()
