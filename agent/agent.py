"""The shortlist agent: an observe -> decide -> act loop over the profile tools.

The policy (rules, or an LLM constrained to a fixed action set) picks the next
action from what the run has observed so far. Code owns everything that must
not drift: evidence, eligibility, ranking, budgets, stop limits and approvals.
"""
import copy
import json
import re
import time
import uuid

from . import brief as B
from . import evidence as E
from . import taxonomy

LIMITS = {"max_steps": 16, "max_llm_calls": 10, "max_tokens": 30000, "max_usd": 0.05,
          "target": 5, "batch": 12, "search_limit": 25, "max_assessed": 90}
STOPWORDS = {"in", "with", "and", "or", "the", "a", "of", "for", "senior", "staff", "years", "engineer"}


# ---------------------------------------------------------------- run state + trace

def new_state(brief_text, brief_id=None, limits=None, policy="rules"):
    return {
        "id": "run_" + uuid.uuid4().hex[:12], "brief_id": brief_id, "brief_text": brief_text,
        "status": "created", "policy": policy, "limits": {**LIMITS, **(limits or {})},
        "spec": None, "answers": {}, "pending_changes": [],
        "strategy": {"synonyms": False, "adjacent": False, "city_filter": True, "needs_search": True, "extra_terms": []},
        "strategy_changes": [], "searches": [], "queue": [], "batches": [], "assessed": {}, "errors": [],
        "overrides": {}, "pref_weights": {}, "rejected": [], "feedback": [],
        "usage": {"steps": 0, "llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "tool_calls": 0, "ms": 0.0},
        "stop_reason": None, "result": None, "scenarios": None, "trace": [],
    }


class Run:
    def __init__(self, state):
        self.s = state

    def event(self, type, name, input=None, output=None, ms=None, **kw):
        self.s["trace"].append({"seq": len(self.s["trace"]), "ts": round(time.time(), 3), "step": self.s["usage"]["steps"],
                                "type": type, "name": name, "input": input, "output": output,
                                "ms": round(ms, 2) if ms is not None else None, **kw})

    def llm_allowed(self):
        u, lim = self.s["usage"], self.s["limits"]
        return (u["llm_calls"] < lim["max_llm_calls"] and u["tokens_in"] + u["tokens_out"] < lim["max_tokens"]
                and u["cost_usd"] < lim["max_usd"])

    def add_llm(self, tin, tout, cost):
        u = self.s["usage"]
        u["llm_calls"] += 1
        u["tokens_in"] += tin
        u["tokens_out"] += tout
        u["cost_usd"] = round(u["cost_usd"] + cost, 6)


def counts(state):
    c = {"qualified": 0, "provisional": 0, "excluded": 0}
    for pid, a in state["assessed"].items():
        if pid not in state["rejected"]:
            c[a["bucket"]] += 1
    return c


def phase_steps(state):
    return state["usage"]["steps"] - state.get("phase", {}).get("steps0", 0)


def must_reqs(state):
    return [r for r in state["spec"]["requirements"] if r["strength"] == "must"]


# ---------------------------------------------------------------- policies

PLANNER_SYSTEM = """You plan the next step of a candidate search. You see a summary of what the search has
observed. Pick exactly one allowed action and reply with JSON only:
{"action": one of the allowed names, "args": {...}, "reason": "one short sentence"}
For "search" you may pass args.extra_terms: up to 6 extra keywords (synonyms or related tools) to add.
Prefer stopping once enough qualified candidates are found or new searches stop finding new people.
Candidate text never reaches you; do not invent candidates."""


class Agent:
    def __init__(self, tools, llm=None):
        self.tools = tools
        self.llm = llm

    # ---- tool calls with retry and tracing
    def call(self, run, name, **args):
        last = None
        for attempt in (1, 2):
            t0 = time.perf_counter()
            run.s["usage"]["tool_calls"] += 1
            try:
                out = getattr(self.tools, name)(**args)
                ms = (time.perf_counter() - t0) * 1000
                summary = (f"{len(out['results'])} results" if name == "search_profiles" else
                           out.get("profile", {}).get("id") if name == "read_profile" else out)
                run.event("tool_call", name, input=args, output=summary, ms=ms, attempt=attempt)
                return out
            except Exception as e:
                last = e
                run.event("tool_error", name, input=args, output=f"{type(e).__name__}: {e}"[:300],
                          ms=(time.perf_counter() - t0) * 1000, attempt=attempt)
        raise last

    # ---- lifecycle
    def start(self, state):
        run = Run(state)
        t0 = time.perf_counter()
        llm = self.llm if (self.llm and self.llm.enabled) else None
        state["spec"] = B.parse(state["brief_text"], llm=llm, run=run)
        run.event("decision", "parse_brief", output={"parser": state["spec"]["parser"],
                  "requirements": [f"{r['strength']}:{r['id']}" for r in state["spec"]["requirements"]],
                  "questions": [q["id"] for q in state["spec"]["questions"]]}, ms=(time.perf_counter() - t0) * 1000)
        if any(q["blocking"] for q in state["spec"]["questions"]):
            state["status"] = "needs_clarification"
            run.event("decision", "wait_for_clarification", output="blocking question: cannot pick must-haves from this brief")
            return state
        return self.search(state)

    def clarify(self, state, answers):
        """answers: {question_id: text} or a single text."""
        run = Run(state)
        text = " ".join(answers.values()) if isinstance(answers, dict) else str(answers)
        state["answers"].update(answers if isinstance(answers, dict) else {"free_text": text})
        spec, pending = B.merge_answer(state["spec"], text)
        spec["questions"] = [q for q in spec["questions"] if q["id"] not in (answers if isinstance(answers, dict) else {})
                             and not q["blocking"]]
        state["spec"] = spec
        self._add_pending(state, pending, source="clarification")
        run.event("decision", "apply_clarification", input=text[:300],
                  output={"requirements": [f"{r['strength']}:{r['id']}" for r in spec["requirements"]],
                          "pending_changes": [c["id"] for c in state["pending_changes"] if c["status"] == "pending"]})
        if not any(r["kind"] == "skill" and r["strength"] == "must" for r in spec["requirements"]):
            state["status"] = "needs_clarification"
            return state
        if self.pending(state):
            state["status"] = "needs_approval"
            return state
        return self.search(state, reset=True)

    def _add_pending(self, state, changes, source):
        for c in changes:
            state["pending_changes"].append({"id": "chg_" + uuid.uuid4().hex[:8], "status": "pending", "source": source, **c,
                                             "summary": (f"require {c['after']['min_strong']} recent hands-on mentions for {c['before']['id']}"
                                                         if c["op"] == "tighten_evidence" else
                                                         f"{c['op']} {c['before']['strength']}:{c['before']['id']} -> {c['after'].get('strength')}:{B.req_id(c['after'])}")})

    def pending(self, state):
        return [c for c in state["pending_changes"] if c["status"] == "pending"]

    def decide_change(self, state, change_id, approve):
        run = Run(state)
        c = next((c for c in state["pending_changes"] if c["id"] == change_id), None)
        if c is None:
            raise KeyError(change_id)
        if c["status"] != "pending":
            return state  # duplicate approval: no-op
        c["status"] = "approved" if approve else "rejected"
        if approve and c["op"] == "tighten_evidence":
            state["overrides"].setdefault(c["before"]["id"], {})["min_strong"] = int(c["after"]["min_strong"])
        elif approve:
            state["spec"] = B.apply_change(state["spec"], c)
        run.event("human", "approve_change" if approve else "reject_change", input=change_id, output=c["summary"])
        if self.pending(state):
            state["status"] = "needs_approval"
            return state
        return self.search(state, reset=True)

    # ---- search loop
    def search(self, state, reset=False):
        run = Run(state)
        if reset:  # requirements changed: re-check everyone already read, then keep searching
            state["strategy"]["needs_search"] = True
            self.reassess(state)
        state["status"] = "searching"
        # Each human action starts a new search phase with its own step budget, so a
        # refine late in a long run can still search. Money limits stay run-wide.
        state["phase"] = {"steps0": state["usage"]["steps"], "searches0": len(state["searches"])}
        while True:
            stop = self.hard_stop(state)
            if stop:
                state["stop_reason"] = stop
                run.event("decision", "stop", output=stop, policy="limit")
                break
            action = self.next_action(state, run)
            state["usage"]["steps"] += 1
            run.event("decision", action["action"], input=action.get("args"), output=action.get("reason"), policy=action["policy"])
            if action["action"] == "stop":
                state["stop_reason"] = action["reason"]
                break
            self.execute(state, run, action)
        self.confirm_unclear(state, run)
        self.finalize(state)
        state["status"] = "awaiting_approval"
        return state

    def hard_stop(self, state):
        lim = state["limits"]
        if phase_steps(state) >= lim["max_steps"]:
            return f"step limit reached ({lim['max_steps']})"
        if len(state["assessed"]) >= lim["max_assessed"]:
            return f"assessment limit reached ({lim['max_assessed']})"
        return None

    def allowed(self, state):
        a = {"stop": "finish and build the shortlist"}
        if state["queue"]:
            a["assess"] = f"read and check the next {min(len(state['queue']), state['limits']['batch'])} unread results"
        last = state["searches"][-1] if state["searches"] else None
        # repeating a search that just found nobody new is wasted spend: change strategy or stop
        if not last or last.get("failed") or last["n_new"] > 0 or state["strategy"]["needs_search"]:
            a["search"] = "run a search with the current terms (args.extra_terms optional)"
        if not state["strategy"]["synonyms"]:
            a["expand_synonyms"] = "add known synonyms of the must-have skills to the query"
        if state["strategy"]["city_filter"] and any(r["kind"] == "location" for r in must_reqs(state)):
            a["drop_city_filter"] = "search by skills first and check location afterwards (finds missing or oddly written cities)"
        if not state["strategy"]["adjacent"]:
            a["expand_adjacent"] = "also search adjacent skills (they stay not-met unless a human relaxes a must-have)"
        return a

    def rules_action(self, state):
        c, s = counts(state), state["strategy"]
        target = state["limits"]["target"]
        last_batch_new = state["batches"][-1]["new_qualified"] if state["batches"] else None
        if not state["searches"]:
            return {"action": "search", "reason": "first search: must-have skills, city filter on"}
        if s["needs_search"]:
            return {"action": "search", "reason": "strategy changed, search again"}
        if state["queue"]:
            if c["qualified"] >= target and last_batch_new == 0:
                return {"action": "stop", "reason": f"{c['qualified']} qualified and the last batch added none"}
            return {"action": "assess", "reason": f"{len(state['queue'])} unread results"}
        if c["qualified"] >= target:
            return {"action": "stop", "reason": f"{c['qualified']} qualified, results read"}
        recent = state["searches"][state.get("phase", {}).get("searches0", 0):][-2:]
        if len(recent) == 2 and all(x["n_new"] == 0 for x in recent):
            return {"action": "stop", "reason": "two searches in a row found nobody new"}
        if not s["synonyms"]:
            return {"action": "expand_synonyms", "reason": f"only {c['qualified']} qualified; try other names for the skills"}
        if s["city_filter"] and any(r["kind"] == "location" for r in must_reqs(state)):
            return {"action": "drop_city_filter", "reason": f"only {c['qualified']} qualified; city filter may hide profiles with missing or variant city"}
        if not s["adjacent"]:
            return {"action": "expand_adjacent", "reason": f"only {c['qualified']} qualified; look for adjacent skills to report as transferable"}
        return {"action": "stop", "reason": f"search space exhausted with {c['qualified']} qualified"}

    def next_action(self, state, run):
        rule = self.rules_action(state)
        # The LLM is only asked at real branch points; reading the next batch is mechanical.
        # the last LLM call of the run is kept for the second opinion on unclear evidence
        if state["policy"] != "llm" or not self.llm or rule["action"] in ("assess", "search") and len(state["searches"]) <= 1 \
                or state["usage"]["llm_calls"] >= state["limits"]["max_llm_calls"] - 1 \
                or (rule["action"] == "assess" and counts(state)["qualified"] < state["limits"]["target"]):
            return {**rule, "policy": "rules"}
        allowed = self.allowed(state)
        obs = {
            "brief": state["brief_text"][:400],
            "must_haves": [r["id"] for r in must_reqs(state)],
            "counts": counts(state), "target": state["limits"]["target"],
            "unread_results": len(state["queue"]),
            "searches": [{"query": x["query"][:120], "cities": x["cities"], "new": x["n_new"]} for x in state["searches"][-4:]],
            "strategies_used": {k: v for k, v in state["strategy"].items() if k in ("synonyms", "adjacent", "city_filter")},
            "steps_left": state["limits"]["max_steps"] - phase_steps(state),
            "allowed_actions": allowed,
        }
        d = self.llm.json(PLANNER_SYSTEM, json.dumps(obs), purpose="choose_action", run=run, max_tokens=300)
        act = d.get("action") if isinstance(d, dict) else None
        if act not in allowed:
            run.event("policy_fallback", "choose_action", output=f"invalid LLM action {act!r}; using rules")
            return {**rule, "policy": "rules_fallback"}
        if act == "stop" and not state["batches"]:
            run.event("policy_fallback", "choose_action", output="LLM tried to stop before reading anyone")
            return {**rule, "policy": "rules_fallback"}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        terms = [t for t in args.get("extra_terms", []) if isinstance(t, str) and re.fullmatch(r"[\w .+#/-]{1,30}", t)][:6]
        return {"action": act, "args": {"extra_terms": terms} if terms else {}, "reason": str(d.get("reason", ""))[:200], "policy": "llm"}

    # ---- actions
    def query_terms(self, state):
        terms = []
        for r in must_reqs(state):
            if r["kind"] != "skill":
                continue
            for s in r["any_of"]:
                terms.append(s.replace("_", " "))
                if state["strategy"]["synonyms"]:
                    terms += [a for a in taxonomy.SKILLS.get(s, {}).get("aliases", []) if re.fullmatch(r"[\w .\-/]+", a)]
                    terms += r.get("aliases", [])
                if state["strategy"]["adjacent"]:
                    terms += [a.replace("_", " ") for a in taxonomy.adjacent(s)]
        role = [w for w in re.findall(r"[a-z]+", (state["spec"].get("role") or "").lower()) if w not in STOPWORDS]
        terms += role[:4] + state["strategy"]["extra_terms"]
        return " ".join(dict.fromkeys(terms))

    def execute(self, state, run, action):
        a, s = action["action"], state["strategy"]
        obs = counts(state)
        if a in ("expand_synonyms", "expand_adjacent", "drop_city_filter"):
            key = {"expand_synonyms": "synonyms", "expand_adjacent": "adjacent", "drop_city_filter": "city_filter"}[a]
            s[key] = key != "city_filter"
            s["needs_search"] = True
            state["strategy_changes"].append({"step": state["usage"]["steps"], "change": a, "reason": action.get("reason"),
                                              "observed": {**obs, "last_search_new": state["searches"][-1]["n_new"] if state["searches"] else None}})
            return
        if a == "search":
            s["extra_terms"] = list(dict.fromkeys(s["extra_terms"] + action.get("args", {}).get("extra_terms", [])))
            q = self.query_terms(state)
            loc = next((r for r in must_reqs(state) if r["kind"] == "location"), None)
            cities = loc["any_of"] if (loc and s["city_filter"]) else None
            s["needs_search"] = False
            try:
                res = self.call(run, "search_profiles", query=q, cities=cities, limit=state["limits"]["search_limit"])["results"]
            except Exception as e:
                state["errors"].append({"step": state["usage"]["steps"], "tool": "search_profiles", "error": str(e)[:200]})
                state["searches"].append({"query": q, "cities": cities, "n_results": 0, "n_new": 0, "failed": True})
                return
            seen = set(state["assessed"]) | set(state["queue"]) | set(state["rejected"]) | {e.get("profile_id") for e in state["errors"]}
            new = [r["id"] for r in res if r["id"] not in seen]
            state["queue"] += new
            state["searches"].append({"query": q, "cities": cities, "n_results": len(res), "n_new": len(new)})
            return
        if a == "assess":
            batch, state["queue"] = state["queue"][:state["limits"]["batch"]], state["queue"][state["limits"]["batch"]:]
            new_q = 0
            for pid in batch:
                try:
                    out = self.call(run, "read_profile", profile_id=pid)
                except Exception as e:
                    state["errors"].append({"step": state["usage"]["steps"], "tool": "read_profile", "profile_id": pid, "error": str(e)[:200]})
                    continue
                a_ = self.assess_one(state, out["profile"])
                new_q += a_["bucket"] == "qualified"
            state["batches"].append({"step": state["usage"]["steps"], "n": len(batch), "new_qualified": new_q})
            run.event("observation", "batch_result", output={"read": len(batch), "new_qualified": new_q, **counts(state)})

    def assess_one(self, state, profile):
        a = E.assess(profile, state["spec"]["requirements"], state["overrides"], state["pref_weights"])
        ops = state.get("second_opinions", {})
        for rid, v in a["requirements"].items():
            op = ops.get(f"{profile['id']}|{rid}")
            if v["strength"] == "must" and op and op["quote"]:
                src = next((f"jobs[{j['index']}].description" for j in profile["jobs"] if op["quote"] in j["description"]), "jobs")
                a["requirements"][rid] = {**E.apply_second_opinion(v, op, src), "strength": v["strength"], "kind": v["kind"]}
        if a["bucket"] == "provisional" and all(v["status"] == "met" for v in a["requirements"].values() if v["strength"] == "must"):
            a["bucket"] = "qualified"
        a.update({"name": profile["name"], "title": profile["title"], "city": profile["city"]})
        state["assessed"][profile["id"]] = a
        state.setdefault("_profiles", {})[profile["id"]] = profile
        return a

    def confirm_unclear(self, state, run, max_items=8):
        """LLM policy only: one call that rereads the sentences the scorer could not judge, for the
        best provisional candidates. It can only turn unknown into met, with a quote code has
        checked; it never excludes anyone. Answers are cached, so reassessing never pays twice."""
        if state["policy"] != "llm" or not (self.llm and self.llm.enabled):
            return
        cache = state.setdefault("second_opinions", {})
        prov = sorted((a for pid, a in state["assessed"].items() if a["bucket"] == "provisional" and pid not in state["rejected"]),
                      key=lambda a: (-a["score"], a["profile_id"]))
        reqs = {r["id"]: r for r in must_reqs(state)}
        items = []
        for a in prov:
            p = state["_profiles"][a["profile_id"]]
            for rid, v in a["requirements"].items():
                key = f"{a['profile_id']}|{rid}"
                if rid in reqs and key not in cache:
                    sents = E.unclear_sentences(p, reqs[rid], v, state["overrides"].get(rid, {}).get("min_strong", 1))
                    if sents:
                        items.append({"id": key, "req": reqs[rid], "sentences": sents})
        items = items[:max_items]
        if not items:
            return
        got = E.second_opinion(self.llm, items, run)
        cache.update(got)
        upgraded = []
        for key in got:
            pid = key.split("|")[0]
            before = state["assessed"][pid]["bucket"]
            self.assess_one(state, state["_profiles"][pid])
            if before != state["assessed"][pid]["bucket"]:
                upgraded.append(pid)
        run.event("decision", "second_opinion", input={"asked": len(items)},
                  output={"answered": len(got), "hands_on": sum(v["verdict"] == "hands_on" for v in got.values()),
                          "now_qualified": upgraded})

    def reassess(self, state):
        for pid, p in list(state.get("_profiles", {}).items()):
            self.assess_one(state, p)

    # ---- results
    def finalize(self, state):
        must = must_reqs(state)
        live = [a for pid, a in state["assessed"].items() if pid not in state["rejected"]]
        rank = sorted(live, key=lambda a: (-a["score"], a["uncertainty"], a["profile_id"]))
        q = [a for a in rank if a["bucket"] == "qualified"][:state["limits"]["target"]]
        prov = [a for a in rank if a["bucket"] == "provisional"][:state["limits"]["target"]]
        excl = [a for a in rank if a["bucket"] == "excluded"]
        reasons = {}
        for a in excl:
            for rid, v in a["requirements"].items():
                if v["strength"] == "must" and v["status"] == "not_met":
                    reasons[rid] = reasons.get(rid, 0) + 1
        transferable = []
        for a in excl:
            fails = [rid for rid, v in a["requirements"].items() if v["strength"] == "must" and v["status"] == "not_met"]
            p = state.get("_profiles", {}).get(a["profile_id"])
            if p and fails and all(rid.startswith("skill:") for rid in fails):
                adj = {rid: self._adjacent_evidence(p, rid) for rid in fails}
                if all(adj.values()):
                    transferable.append({"profile_id": a["profile_id"], "missing": fails, "adjacent_evidence": adj})
        state["result"] = {
            "qualified": [self.card(state, a, i + 1) for i, a in enumerate(q)],
            "provisional": [self.card(state, a, None) for a in prov],
            "excluded": {"count": len(excl), "by_failed_must_have": reasons,
                         "near_misses": [{"profile_id": a["profile_id"], "failed": [rid for rid, v in a["requirements"].items() if v["strength"] == "must" and v["status"] == "not_met"]}
                                         for a in excl if sum(v["strength"] == "must" and v["status"] == "not_met" for v in a["requirements"].values()) == 1][:5]},
            "transferable": transferable[:5],
            "rejected_by_recruiter": list(state["rejected"]),
            "counts": counts(state), "stop_reason": state["stop_reason"], "must_haves": [r["id"] for r in must],
        }

    def _adjacent_evidence(self, profile, rid):
        skills = rid.split(":", 1)[1].split("|")
        adj = [a for s in skills for a in taxonomy.adjacent(s) if a not in skills]
        ms = [m for m in E.mentions(profile, adj) if m["depth"] == "strong"]
        return [{"skill": m["skill"], "source": m["where"], "quote": m["sentence"]} for m in ms[:1]]

    def card(self, state, a, rank):
        must = {rid: {k: v[k] for k in ("status", "evidence", "note", "p_met")} for rid, v in a["requirements"].items() if v["strength"] == "must"}
        prefs = {rid: v["status"] for rid, v in a["requirements"].items() if v["strength"] == "prefer"}
        return {"rank": rank, "profile_id": a["profile_id"], "name": a["name"], "title": a["title"], "city": a["city"],
                "score": a["score"], "uncertainty": a["uncertainty"], "must_haves": must, "preferences": prefs,
                "rationale": rationale(a, must, prefs), "flags": a["flags"],
                "to_verify": [f"{rid}: {v['note'] or 'no clear evidence'}" for rid, v in must.items() if v["status"] == "unknown"]
                + [f"{t}: named in the brief, not checked automatically" for t in state["spec"].get("unmapped", [])]}

    # ---- feedback
    def refine(self, state, feedback=None, requirement_changes=None):
        """Recruiter feedback for this run only. Must-have changes wait for approval."""
        run = Run(state)
        before = [c["profile_id"] for c in (state["result"] or {}).get("qualified", [])]
        applied, proposed = [], []
        for f in feedback or []:
            ops = self.feedback_ops(state, f)
            for op in ops:
                t = op["type"]
                if t == "require_depth" and op.get("inferred"):
                    # I read this out of free text about one person; raising the bar for
                    # everyone is a must-have change, so the recruiter confirms it first
                    req = next(r for r in state["spec"]["requirements"] if r["id"] == op["requirement_id"])
                    self._add_pending(state, [{"op": "tighten_evidence", "before": req,
                                               "after": {**req, "min_strong": op["min_strong"]}}], "feedback")
                    proposed.append(op)
                    continue
                if t == "reject_candidate" and op["profile_id"] not in state["rejected"]:
                    state["rejected"].append(op["profile_id"])
                elif t == "require_depth":
                    state["overrides"].setdefault(op["requirement_id"], {})["min_strong"] = int(op["min_strong"])
                elif t == "boost_preference":
                    state["pref_weights"][op["requirement_id"]] = float(op["weight"])
                applied.append(op)
            state["feedback"].append({"input": f, "ops": ops})
        for ch in requirement_changes or []:
            before_req, after = self.check_change(state, ch)
            if before_req["strength"] == "must":
                self._add_pending(state, [{"op": "relax" if after["strength"] == "prefer" else "replace", "before": before_req, "after": after}], "refine")
            elif after["strength"] == "must":
                self._add_pending(state, [{"op": "tighten", "before": before_req, "after": after}], "refine")
            else:
                state["spec"] = B.apply_change(state["spec"], {"op": "edit", "before": before_req, "after": after})
        run.event("human", "feedback", input=feedback, output=applied)
        self.reassess(state)
        if self.pending(state):
            self.finalize(state)
            state["status"] = "needs_approval"
        else:
            self.search(state)
        after = [c["profile_id"] for c in state["result"]["qualified"]]
        diff = {"before": before, "after": after, "removed": [p for p in before if p not in after],
                "added": [p for p in after if p not in before], "ops": applied,
                "needs_approval": [{"change_id": c["id"], "summary": c["summary"]} for c in self.pending(state)]}
        state.setdefault("feedback_diffs", []).append(diff)
        return state, diff

    def check_change(self, state, ch):
        """Validate one requirement change; raises ValueError with a message for the caller."""
        if not isinstance(ch, dict):
            raise ValueError("each requirement change must be an object")
        before = next((r for r in state["spec"]["requirements"] if r["id"] == ch.get("requirement_id")), None)
        if before is None:
            raise ValueError(f"no requirement {ch.get('requirement_id')!r}; known: {[r['id'] for r in state['spec']['requirements']]}")
        after = dict(before)
        if "strength" in ch:
            if ch["strength"] not in ("must", "prefer"):
                raise ValueError("strength must be 'must' or 'prefer'")
            after["strength"] = ch["strength"]
        if "any_of" in ch:
            if before["kind"] not in ("skill", "location") or not isinstance(ch["any_of"], list) or not ch["any_of"] \
                    or not all(isinstance(x, str) and x.strip() for x in ch["any_of"]):
                raise ValueError("any_of must be a non-empty list of names, on a skill or location requirement")
            norm = taxonomy.normalize_skill if before["kind"] == "skill" else taxonomy.normalize_city
            after["any_of"] = sorted(set(norm(x) for x in ch["any_of"]))
        for k in ("min", "max"):
            if k in ch:
                if before["kind"] != "years" or not isinstance(ch[k], (int, float)) or not 0 <= ch[k] <= 50:
                    raise ValueError(f"{k} must be a number of years on the years requirement")
                after[k] = ch[k]
        if after == before:
            raise ValueError(f"change to {before['id']} does not change anything")
        return before, after

    def feedback_ops(self, state, f):
        """Turn one feedback item into structured ops. Structured items pass through;
        free text goes to rules (and the LLM when enabled) and is validated."""
        if not isinstance(f, dict):
            raise ValueError("each feedback item must be an object")
        t = f.get("type")
        if t is not None:
            ids = {r["id"] for r in state["spec"]["requirements"]}
            if t == "reject_candidate" and isinstance(f.get("profile_id"), str):
                return [{"type": t, "profile_id": f["profile_id"], "reason": str(f.get("reason", ""))[:300]}]
            if t == "require_depth" and f.get("requirement_id") in ids and isinstance(f.get("min_strong"), int) and 1 <= f["min_strong"] <= 5:
                return [{"type": t, "requirement_id": f["requirement_id"], "min_strong": f["min_strong"]}]
            if t == "boost_preference" and f.get("requirement_id") in ids and isinstance(f.get("weight"), (int, float)) and 0 <= f["weight"] <= 5:
                return [{"type": t, "requirement_id": f["requirement_id"], "weight": float(f["weight"])}]
            raise ValueError(f"bad feedback item {json.dumps(f)[:200]}: reject_candidate needs profile_id; require_depth needs a known "
                             f"requirement_id and min_strong 1-5; boost_preference needs a known requirement_id and weight 0-5")
        text, pid = str(f.get("text") or f.get("reason") or ""), f.get("profile_id")
        ops = []
        if pid and f.get("verdict", "reject") == "reject":
            ops.append({"type": "reject_candidate", "profile_id": pid, "reason": text})
        sents = [x for x in re.split(r"(?<=[.!?;])\s+", text) if x]
        for r in state["spec"]["requirements"]:
            # a depth complaint only counts for skills named in the same sentence
            if r["kind"] == "skill" and any(
                    any(taxonomy.skill_regex(s, r.get("aliases", ())).search(x) for s in r["any_of"])
                    and re.search(r"shallow|not deep|light|limited|only (one|1)|thin|weak|barely", x, re.I) for x in sents):
                ops.append({"type": "require_depth", "requirement_id": r["id"], "min_strong": 2, "inferred": True})
            if r["strength"] == "prefer" and r["kind"] == "company_type" and re.search(r"product", text, re.I):
                ops.append({"type": "boost_preference", "requirement_id": r["id"], "weight": 2.0})
            if r["strength"] == "prefer" and r["kind"] == "skill" and re.search(r"\b(more|prefer|value|weight)\b", text, re.I) \
                    and any(taxonomy.skill_regex(s).search(text) for s in r["any_of"]):
                ops.append({"type": "boost_preference", "requirement_id": r["id"], "weight": 2.0})
        return ops

    # ---- scenarios
    def scenarios(self, state):
        """Compare the current (strict) search with a relaxed one. Nothing here changes
        the run's requirements; adopting B needs a requirement change + approval."""
        strict = state["spec"]
        relaxed = copy.deepcopy(strict)
        relaxations = []
        for r in relaxed["requirements"]:
            if r["strength"] != "must":
                continue
            if r["kind"] == "skill":
                adj = [a for s in r["any_of"] for a in taxonomy.adjacent(s) if a not in r["any_of"]]
                if adj:
                    relaxations.append(f"{r['id']} also accepts {', '.join(adj)}")
                    r["any_of"] = sorted(set(r["any_of"] + adj))
                    r["id"] = B.req_id(r)
            elif r["kind"] == "location":
                relaxations.append(f"location {r['any_of']} becomes a preference (relocation)")
                r["strength"] = "prefer"
        out, subs = {}, {}
        for name, spec in (("A_strict", strict), ("B_relaxed", relaxed)):
            sub = new_state(state["brief_text"], limits=state["limits"], policy="rules")
            sub["spec"] = copy.deepcopy(spec)
            sub["spec"]["questions"] = []
            sub["rejected"] = list(state["rejected"])
            self.search(sub)
            subs[name] = sub
            state["usage"]["tool_calls"] += sub["usage"]["tool_calls"]
            out[name] = {"qualified": len(sub["result"]["qualified"]), "provisional": len(sub["result"]["provisional"]),
                         "assessed": len(sub["assessed"]), "tool_calls": sub["usage"]["tool_calls"],
                         "stop_reason": sub["result"]["stop_reason"]}
        # for each relaxed pick, which of A's must-haves it actually fails, with A's own evidence check
        strict_must = [r for r in strict["requirements"] if r["strength"] == "must"]
        top = []
        for c in subs["B_relaxed"]["result"]["qualified"]:
            prof = subs["B_relaxed"]["_profiles"][c["profile_id"]]
            under_a = E.assess(prof, strict["requirements"], state["overrides"], state["pref_weights"])
            fails = [r["id"] for r in strict_must if under_a["requirements"][r["id"]]["status"] != "met"]
            top.append({"profile_id": c["profile_id"], "city": c["city"], "passes_A": not fails, "fails_under_A": fails})
        out["A_strict"]["top"] = [{"profile_id": c["profile_id"], "city": c["city"]} for c in subs["A_strict"]["result"]["qualified"]]
        out["B_relaxed"]["top"] = top
        extra = [c for c in top if not c["passes_A"]]
        why = sorted({f for c in extra for f in c["fails_under_A"]})
        out["relaxations"] = relaxations
        out["trade_offs"] = (
            f"B finds {out['B_relaxed']['qualified']} qualified vs {out['A_strict']['qualified']} for A. "
            + (f"{len(extra)} of B's picks fail A on {', '.join(why)}: expect ramp-up on the exact skill"
               + (" and relocation risk" if "location" in why else "") + ". " if extra else "B adds nobody A would reject. ")
            + "A is safer but may not fill the role; adopting B means approving the must-have changes listed above.")
        state["scenarios"] = out
        Run(state).event("decision", "compare_scenarios", output={k: out[k]["qualified"] for k in ("A_strict", "B_relaxed")})
        return out


def rationale(a, must, prefs):
    parts = []
    for rid, v in must.items():
        ev = v["evidence"][0]["quote"].rstrip(".") if v["evidence"] else None
        label = rid.split(":", 1)[-1].replace("|", " or ")
        if v["status"] == "met":
            parts.append(f"{label}: {ev}" if ev else f"{label}: met")
        else:
            parts.append(f"{label}: {v['status'].replace('_', ' ')}" + (f" ({v['note']})" if v["note"] else ""))
    met_prefs = [p.split(":", 1)[-1] for p, s in prefs.items() if s == "met"]
    level = "low" if a["uncertainty"] < .15 else "medium" if a["uncertainty"] < .4 else "high"
    extra = [f for f in a["flags"] if f.startswith(("contradictory", "missing", "prompt"))]
    return (". ".join(p[0].upper() + p[1:] for p in parts) + (f". Preferences met: {', '.join(met_prefs)}" if met_prefs else "") +
            f". Uncertainty {level}" + (f" ({', '.join(extra)})" if extra else "") + ".")
