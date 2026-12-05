"""Run any briefs file against any profiles file, with no scripted recruiter.

python scripts/run_unseen.py --briefs my_briefs.json --profiles my_profiles.json
make run BRIEFS=my_briefs.json PROFILES=my_profiles.json

Each brief goes through the HTTP API (in-process). If the agent needs an answer,
the run stops there and the questions are saved; answer them with --answers
'{"brief_id": "answer text"}' or through POST /runs/{id}/clarify on a server.
Every finished run also gets the strict vs relaxed scenario comparison.
Writes outputs/unseen/<brief_id>.json and a summary line per brief.
Add --policy llm (with LLM_ENABLED=1 and your own key) to use the LLM planner.
"""
import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--briefs", required=True)
    ap.add_argument("--profiles", default=str(ROOT / "data" / "profiles.json"))
    ap.add_argument("--answers", default="{}", help="JSON object: brief id -> clarification text")
    ap.add_argument("--policy", default="rules", choices=["rules", "llm"])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "unseen"))
    a = ap.parse_args()
    # must be set before the tools load the profile store
    os.environ["PROFILES_PATH"] = str(pathlib.Path(a.profiles).resolve())
    os.environ.setdefault("DB_PATH", str(pathlib.Path(a.out).resolve() / "runs.db"))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    answers = json.loads(a.answers)

    from fastapi.testclient import TestClient
    from agent import api
    c = TestClient(api.app)

    def call(method, path, body=None):
        r = c.request(method, path, json=body)
        if r.status_code >= 400:
            raise SystemExit(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json()

    briefs = json.loads(pathlib.Path(a.briefs).read_text())
    for b in briefs:
        bid = str(b.get("id") or f"brief_{briefs.index(b) + 1}")
        run = call("POST", "/runs", {"brief_text": b["text"], "policy": a.policy})
        rid, log = run["id"], {"brief": b, "steps": []}
        if run["status"] == "needs_clarification":
            log["steps"].append({"action": "questions", "questions": run["spec"]["questions"]})
            if bid in answers:
                run = call("POST", f"/runs/{rid}/clarify", {"answers": answers[bid]})
                log["steps"].append({"action": "clarify", "answer": answers[bid], "status": run["status"]})
        if run["status"] == "awaiting_approval":
            log["steps"].append({"action": "scenarios", "scenarios": call("POST", f"/runs/{rid}/scenarios")})
        log["state"] = call("GET", f"/runs/{rid}")
        log["result"] = log["state"].get("result")
        log["trace"] = call("GET", f"/runs/{rid}/trace")
        (out / f"{bid}.json").write_text(json.dumps(log, indent=1, default=str))
        res = log["result"] or {}
        print(f"{bid:16s} status={run['status']:20s} qualified={[x['profile_id'] for x in res.get('qualified', [])]} "
              f"provisional={len(res.get('provisional', []))} strategy_changes={len(log['state']['strategy_changes'])} "
              f"stop={log['state'].get('stop_reason')!r}")
    print(f"saved to {out}/  (approve with POST /runs/{{id}}/approve on a running server)")


if __name__ == "__main__":
    main()
