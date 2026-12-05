import json

import pytest

from agent.agent import Agent, new_state
from agent.llm import ScriptedLLM

from .conftest import BRIEFS, LABELS, gold_must, raw_profile, run_brief


@pytest.mark.parametrize("bid", list(BRIEFS))
def test_shortlist_never_includes_a_known_failure(agent, bid):
    s = run_brief(agent, bid)
    assert s["status"] == "awaiting_approval"
    for c in s["result"]["qualified"]:
        assert "not_met" not in gold_must(bid, c["profile_id"]).values(), (bid, c["profile_id"])
        assert all(v["status"] == "met" for v in c["must_haves"].values())
    for c in s["result"]["provisional"]:
        statuses = [v["status"] for v in c["must_haves"].values()]
        assert "not_met" not in statuses and "unknown" in statuses and c["to_verify"]


def test_unmapped_brief_terms_land_in_to_verify(agent):
    s = new_state("Senior Rust firmware engineer in Pune, 6+ years, with ISO 26262 and COBOL.")
    agent.start(s)
    assert all(any(v.startswith("COBOL") for v in c["to_verify"]) for c in s["result"]["qualified"] + s["result"]["provisional"])


def test_evidence_quotes_are_exact_text_from_the_source(agent):
    s = run_brief(agent, "b1_clear")
    assert len(s["result"]["qualified"]) == 5
    for c in s["result"]["qualified"]:
        raw = json.dumps(raw_profile(c["profile_id"]))
        for rid, v in c["must_haves"].items():
            assert v["evidence"], rid
            for e in v["evidence"]:
                assert json.dumps(e["quote"])[1:-1] in raw, (c["profile_id"], rid, e["quote"])
        assert c["rationale"]


def test_hard_brief_adapts_twice_and_stops_with_a_reason(agent):
    s = run_brief(agent, "b4_hard")
    changes = [c["change"] for c in s["strategy_changes"]]
    assert len(changes) >= 2 and "expand_synonyms" in changes and "drop_city_filter" in changes
    assert s["stop_reason"] and s["result"]["qualified"]
    assert set(c["profile_id"] for c in s["result"]["qualified"]) <= set(LABELS["b4_hard"]["all_relevant"])
    # the agent recorded what it saw when it changed course
    assert all("qualified" in c["observed"] for c in s["strategy_changes"])


def test_clear_brief_stops_early_without_needless_expansion(agent):
    s = run_brief(agent, "b1_clear")
    assert s["strategy_changes"] == [] and "qualified" in s["stop_reason"]


def test_step_limit_is_enforced(agent):
    s = new_state(BRIEFS["b4_hard"], "b4_hard", limits={"max_steps": 3})
    agent.start(s)
    assert s["usage"]["steps"] == 3 and s["stop_reason"].startswith("step limit")
    assert s["status"] == "awaiting_approval" and s["result"] is not None


class Flaky:
    """Fails the first search and every read of one profile."""

    def __init__(self, inner):
        self.inner, self.searches = inner, 0

    def search_profiles(self, **kw):
        self.searches += 1
        if self.searches == 1:
            raise TimeoutError("search backend timed out")
        return self.inner.search_profiles(**kw)

    def read_profile(self, profile_id):
        if profile_id == "p071":
            raise ConnectionError("profile store unavailable")
        return self.inner.read_profile(profile_id)


def test_tool_failures_are_retried_logged_and_survived(tools):
    ag = Agent(Flaky(tools))
    s = new_state(BRIEFS["b4_hard"], "b4_hard")
    ag.start(s)
    errs = [e for e in s["trace"] if e["type"] == "tool_error"]
    assert any(e["name"] == "search_profiles" and e["attempt"] == 1 for e in errs)
    assert any(e["tool"] == "read_profile" and e["profile_id"] == "p071" for e in s["errors"])
    assert s["status"] == "awaiting_approval"
    assert "p071" not in s["assessed"]


def test_invalid_llm_action_falls_back_to_rules(tools):
    llm = ScriptedLLM([None] + [{"action": "delete_database", "args": {}}] * 20)
    ag = Agent(tools, llm)
    s = new_state(BRIEFS["b4_hard"], "b4_hard", policy="llm")
    ag.start(s)
    assert any(e["type"] == "policy_fallback" for e in s["trace"])
    assert s["status"] == "awaiting_approval" and s["result"]["qualified"]


def test_llm_policy_can_steer_and_add_terms(tools):
    llm = ScriptedLLM([None, {"action": "search", "args": {"extra_terms": ["asil", "bad;term"]}, "reason": "try safety terms"}]
                      + [{"action": "stop", "reason": "done"}] * 10)
    ag = Agent(tools, llm)
    s = new_state(BRIEFS["b4_hard"], "b4_hard", policy="llm")
    ag.start(s)
    assert s["strategy"]["extra_terms"] == ["asil"]  # the unsafe term was dropped
    assert any(e["type"] == "decision" and e.get("policy") == "llm" for e in s["trace"])


def test_llm_budget_caps_calls(tools):
    llm = ScriptedLLM([{"action": "expand_synonyms", "reason": "x"}] * 50)
    ag = Agent(tools, llm)
    s = new_state(BRIEFS["b4_hard"], "b4_hard", policy="llm", limits={"max_llm_calls": 2})
    ag.start(s)
    # never more than the cap; the planner leaves the last call for the second opinion
    assert s["usage"]["llm_calls"] <= 2 and len(llm.calls) <= 2
    assert s["status"] == "awaiting_approval" and s["result"]["qualified"]


def test_recruiter_feedback_changes_the_shortlist_for_this_run_only(agent):
    s = run_brief(agent, "b1_clear")
    first = s["result"]["qualified"][0]["profile_id"]
    s, diff = agent.refine(s, [{"profile_id": first, "verdict": "reject", "text": "Kafka work looks shallow, only one project"}])
    assert first in diff["removed"] and first in s["rejected"]
    # the depth rule was inferred from free text, so it waits for the recruiter
    assert s["status"] == "needs_approval" and "skill:kafka" not in s["overrides"]
    chg = diff["needs_approval"][0]
    assert "2 recent hands-on mentions for skill:kafka" in chg["summary"]
    agent.decide_change(s, chg["change_id"], True)
    assert s["overrides"]["skill:kafka"]["min_strong"] == 2
    for c in s["result"]["qualified"]:
        assert c["must_haves"]["skill:kafka"]["status"] == "met"
    fresh = run_brief(agent, "b1_clear")  # a new run is unaffected: nothing was learned globally
    assert fresh["result"]["qualified"][0]["profile_id"] == first


def test_preference_boost_reorders_without_touching_must_haves(agent):
    s = run_brief(agent, "b1_clear")
    musts = [r["id"] for r in s["spec"]["requirements"] if r["strength"] == "must"]
    s, diff = agent.refine(s, [{"type": "boost_preference", "requirement_id": "skill:distributed_systems", "weight": 3.0}])
    assert [r["id"] for r in s["spec"]["requirements"] if r["strength"] == "must"] == musts
    top = s["result"]["qualified"][0]
    assert top["preferences"]["skill:distributed_systems"] == "met"


def test_scenarios_compare_strict_and_relaxed(agent):
    s = run_brief(agent, "b4_hard")
    reqs_before = json.dumps(s["spec"]["requirements"])
    out = agent.scenarios(s)
    assert out["B_relaxed"]["qualified"] > out["A_strict"]["qualified"]
    assert out["relaxations"] and out["trade_offs"]
    assert json.dumps(s["spec"]["requirements"]) == reqs_before  # comparing never changes the run


def test_feedback_cues_only_apply_to_skills_in_the_same_sentence(agent):
    s = run_brief(agent, "b2_vague")
    ops = agent.feedback_ops(s, {"text": "Python looks light, mostly notebooks. We also value Tableau more."})
    assert {"type": "require_depth", "requirement_id": "skill:python", "min_strong": 2, "inferred": True} in ops
    assert not any(o["type"] == "require_depth" and o["requirement_id"] == "skill:tableau" for o in ops)
    assert {"type": "boost_preference", "requirement_id": "skill:tableau", "weight": 2.0} in ops


def test_llm_cannot_repeat_a_search_that_found_nobody_new(tools):
    llm = ScriptedLLM([None] + [{"action": "search", "reason": "need more"}] * 30)
    s = new_state(BRIEFS["b4_hard"], "b4_hard", policy="llm")
    Agent(tools, llm).start(s)
    sr = s["searches"]
    assert not any(a["n_new"] == 0 and (a["query"], a["cities"]) == (b["query"], b["cities"]) for a, b in zip(sr, sr[1:])), sr
    assert any(e["type"] == "policy_fallback" for e in s["trace"])


def test_a_late_change_gets_a_fresh_step_budget(agent):
    s = new_state(BRIEFS["b4_hard"], "b4_hard", limits={"max_steps": 8})
    agent.start(s)
    assert s["stop_reason"].startswith("step limit")
    first = s["usage"]["steps"]
    s, _ = agent.refine(s, requirement_changes=[{"requirement_id": "skill:rust", "any_of": ["rust", "cpp"]}])
    agent.decide_change(s, agent.pending(s)[0]["id"], True)
    assert s["usage"]["steps"] > first  # it searched again instead of stopping on the old count


def test_scenario_tradeoffs_name_what_relaxed_picks_fail(agent):
    s = run_brief(agent, "b4_hard")
    out = agent.scenarios(s)
    for c in out["B_relaxed"]["top"]:
        assert c["passes_A"] == (not c["fails_under_A"])
    a_ids = {c["profile_id"] for c in out["A_strict"]["top"]}
    assert all(c["passes_A"] for c in out["B_relaxed"]["top"] if c["profile_id"] in a_ids)
    assert any(not c["passes_A"] for c in out["B_relaxed"]["top"]) and "fail A on" in out["trade_offs"]


def test_second_opinion_only_upgrades_with_a_checked_quote(tools):
    from agent import evidence as E
    from agent.profiles import normalize
    req = {"kind": "skill", "any_of": ["kafka"], "id": "skill:kafka", "strength": "must"}
    sent = "Kafka is the backbone of my current project and I tune its partitions weekly."
    p = normalize({"id": "x", "jobs": [{"company": "A", "title": "Engineer", "start": "2022-01", "description": sent}]})
    r = E.check(p, req)
    assert r["status"] == "unknown" and E.unclear_sentences(p, req, r) == [sent]
    items = [{"id": "a", "req": req, "sentences": [sent]}, {"id": "b", "req": req, "sentences": [sent]},
             {"id": "c", "req": req, "sentences": [sent]}]
    got = E.second_opinion(ScriptedLLM([{"items": [
        {"id": "a", "verdict": "hands_on", "quote": sent},
        {"id": "b", "verdict": "hands_on", "quote": "Kafka expert who built everything"},  # not in the profile
        {"id": "c", "verdict": "hands_on", "quote": "I tune its partitions weekly."},  # does not name the skill
        {"id": "zzz", "verdict": "hands_on", "quote": sent}]}]), items)
    assert set(got) == {"a", "b", "c"}
    assert [got[k]["verdict"] for k in "abc"] == ["hands_on", "unclear", "unclear"]
    assert E.apply_second_opinion(r, got["a"], "jobs[0].description")["status"] == "met"
    assert E.apply_second_opinion(r, got["b"], "jobs[0].description")["status"] == "unknown"
    # it can never exclude: not_hands_on leaves unknown as unknown, and met/not_met are never touched
    assert E.apply_second_opinion(r, {"verdict": "not_hands_on", "quote": sent}, "x")["status"] == "unknown"
    assert E.apply_second_opinion({**r, "status": "not_met"}, got["a"], "x")["status"] == "not_met"
    # negated or observed mentions are never sent
    p2 = normalize({"id": "y", "jobs": [{"start": "2022-01", "description": sent + " Evaluated Kafka but the team chose RabbitMQ instead."}]})
    assert E.unclear_sentences(p2, req, {"status": "unknown"}) == []


def test_second_opinion_runs_once_within_budget_and_only_on_llm_policy(tools):
    def hands_on_all(items):
        return {"items": [{"id": it["id"], "verdict": "hands_on", "quote": it["sentences"][0]} for it in items]}

    class Echo(ScriptedLLM):
        def json(self, system, user, purpose="", run=None, max_tokens=600):
            if purpose == "second_opinion":
                self.responses.insert(0, hands_on_all(json.loads(user)["items"]))
            return super().json(system, user, purpose, run, max_tokens)

    llm = Echo([None] + [{"action": "stop", "reason": "done"}] * 20)
    s = new_state(BRIEFS["b3_complex"], "b3_complex", policy="llm")
    Agent(tools, llm).start(s)
    assert llm.calls.count("second_opinion") <= 1 and s["usage"]["llm_calls"] <= s["limits"]["max_llm_calls"]
    for c in s["result"]["qualified"]:
        for v in c["must_haves"].values():
            if v["evidence"] and v["evidence"][0].get("depth") == "llm_confirmed":
                assert json.dumps(v["evidence"][0]["quote"])[1:-1] in json.dumps(raw_profile(c["profile_id"]))
    rules = new_state(BRIEFS["b3_complex"], "b3_complex")
    Agent(tools, llm).start(rules)
    assert "second_opinions" not in rules
