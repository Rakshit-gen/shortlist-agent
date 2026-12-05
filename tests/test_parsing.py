import pytest
from agent import brief as B
from agent import taxonomy
from agent.llm import ScriptedLLM

from .conftest import BRIEFS, LABELS


def ids(spec, strength=None):
    return {r["id"] for r in spec["requirements"] if strength is None or r["strength"] == strength}


def test_skill_matching_respects_word_boundaries():
    assert taxonomy.find_skills("JavaScript and React") == ["javascript", "react"]
    assert "java" in taxonomy.find_skills("Java 17 and Spring Boot")
    assert "c" not in taxonomy.find_skills("C++ and C#")
    assert "kubernetes" in taxonomy.find_skills("ran K8s on EKS")
    assert taxonomy.normalize_city("Bangalore, KA") == "bengaluru"


def test_clear_brief_separates_must_and_preference():
    s = B.parse_rules(BRIEFS["b1_clear"])
    assert ids(s, "must") == {"skill:java", "skill:kafka", "location", "years"}
    assert ids(s, "prefer") == {"company_type:product", "skill:distributed_systems"}
    years = next(r for r in s["requirements"] if r["kind"] == "years")
    assert (years["min"], years["max"]) == (5, 8)
    assert not any(q["blocking"] for q in s["questions"])  # can search, but still asks useful questions
    assert any("hard range" in q["question"] for q in s["questions"])


def test_complex_brief_any_of_leadership_and_exclusion():
    s = B.parse_rules(BRIEFS["b3_complex"])
    assert "skill:aws|gcp" in ids(s, "must")
    assert {"leadership", "exclusion:research_only", "skill:production_ml"} <= ids(s, "must")
    assert ids(s, "prefer") == {"skill:recommender"}


def test_vague_brief_blocks_on_clarification():
    s = B.parse_rules(BRIEFS["b2_vague"])
    assert s["questions"][0]["blocking"]
    assert "role and core skills" in s["unknowns"] and s["inferred"]


def test_rules_parser_matches_gold_for_all_briefs_after_clarification():
    for bid, text in BRIEFS.items():
        s = B.parse_rules(text)
        if LABELS[bid]["clarified"]:
            s, pending = B.merge_answer(s, LABELS[bid]["clarified"])
            for c in pending:
                s = B.apply_change(s, c)
        got = {(r["strength"], r["id"]) for r in s["requirements"]}
        assert got == {(r["strength"], r["id"]) for r in LABELS[bid]["requirements"]}, bid


def test_relaxing_a_must_have_is_pending_not_applied():
    s = B.parse_rules(BRIEFS["b5_transferable"])
    assert any(q["id"] == "q_learnable_kubernetes" for q in s["questions"])
    new, pending = B.merge_answer(s, LABELS["b5_transferable"]["clarified"])
    assert {c["before"]["id"] for c in pending} == {"skill:kubernetes", "skill:terraform"}
    assert "skill:kubernetes" in ids(new, "must")  # still a must until approved


def test_malformed_llm_output_falls_back_to_rules():
    llm = ScriptedLLM(["this is not json", {"requirements": "nope"}])
    s = B.parse(BRIEFS["b1_clear"], llm=llm)
    assert s["parser"] == "rules" and "skill:java" in ids(s, "must")
    s = B.parse(BRIEFS["b1_clear"], llm=llm)
    assert s["parser"] == "rules" and any("LLM parse unusable" in n for n in s["notes"])


def test_llm_parse_is_validated_and_unknown_skills_keep_aliases():
    llm = ScriptedLLM([{"role": "Elixir dev", "requirements": [
        {"kind": "skill", "strength": "must", "any_of": ["Elixir"], "aliases": ["Phoenix", "BEAM"]},
        {"kind": "skill", "strength": "must", "any_of": ["Apache Kafka"]},
        {"kind": "location", "strength": "must", "any_of": ["Bangalore", "Atlantis"]},
        {"kind": "years", "strength": "must", "min": "4"},
        {"kind": "teleport", "strength": "must"}]}])
    s = B.parse("Elixir dev with Kafka in Bangalore, 4+ years", llm=llm, mode="llm")
    assert s["parser"] == "llm"
    elixir = next(r for r in s["requirements"] if r["id"] == "skill:elixir")
    assert "Phoenix" in elixir["aliases"]
    assert "skill:kafka" in ids(s) and next(r for r in s["requirements"] if r["kind"] == "location")["any_of"] == ["bengaluru"]
    assert not any(r["kind"] == "teleport" for r in s["requirements"])


def test_hybrid_parse_keeps_rules_authoritative():
    from agent.brief import parse
    from agent.llm import ScriptedLLM
    from .conftest import BRIEFS
    llm_out = {"role": "x", "requirements": [
        {"kind": "skill", "any_of": ["distributed_systems"], "strength": "must"},   # rules say prefer: rules win
        {"kind": "skill", "any_of": ["devops_engineer"], "strength": "must"},       # invented: dropped
        {"kind": "skill", "any_of": ["docker"], "strength": "must"}],               # real and missed: added as prefer
        "questions": [{"id": "q_team", "question": "How big is the team?"}], "unknowns": ["team size"]}
    spec = parse(BRIEFS["b1_clear"], llm=ScriptedLLM([llm_out]))
    reqs = {r["id"]: r["strength"] for r in spec["requirements"]}
    assert spec["parser"] == "hybrid" and reqs["skill:distributed_systems"] == "prefer"
    assert "skill:devops_engineer" not in reqs and reqs.get("skill:docker") == "prefer"
    assert "team size" in spec["unknowns"]


def test_hybrid_keeps_unknown_skills_only_when_the_brief_names_them():
    out = {"role": "x", "requirements": [{"kind": "skill", "strength": "must", "any_of": ["Elixir"]},
                                         {"kind": "skill", "strength": "must", "any_of": ["growth_analytics"]}]}
    s = B.parse("Elixir developer in Bangalore, 4+ years", llm=ScriptedLLM([out]))
    assert "skill:elixir" in ids(s) and "skill:growth_analytics" not in ids(s)


def test_unknown_terms_are_flagged_not_dropped():
    s = B.parse_rules("Senior Rust firmware engineer in Pune, 6+ years, with ISO 26262 and COBOL.")
    assert s["unmapped"] == ["COBOL"] and any(q["id"] == "q_unmapped" for q in s["questions"])
    for bid in BRIEFS:
        assert B.parse_rules(BRIEFS[bid])["unmapped"] == [], bid


@pytest.mark.parametrize("text,must,prefer,not_needed", [
    ("Backend engineer in Bengaluru with Java. Kafka is nice to have. No Python needed.", {"skill:java"}, {"skill:kafka"}, "python"),
    ("Java engineer in Pune, 5+ years, Python is not required.", {"skill:java"}, set(), "python"),
    ("We do not need Kafka; Java engineer in Pune, 5+ years.", {"skill:java"}, set(), "kafka"),
    ("Java engineer in Pune, 5+ years, now needs Kafka.", {"skill:java", "skill:kafka"}, set(), None),
    ("Java or Go engineer, at least five years, Pune.", {"skill:go|java"}, set(), None),
    ("Java engineer in Pune, 6 or more years. Must not be from a services company.", {"skill:java", "company_type:product"}, set(), None),
])
def test_recruiter_phrasings(text, must, prefer, not_needed):
    s = B.parse_rules(text)
    got_must = {r["id"] for r in s["requirements"] if r["strength"] == "must" and r["kind"] in ("skill", "company_type")}
    got_pref = {r["id"] for r in s["requirements"] if r["strength"] == "prefer"}
    assert got_must == must and got_pref == prefer
    assert any(r["kind"] == "years" for r in s["requirements"]) == ("year" in text)
    if not_needed:
        assert any(not_needed in n for n in s["notes"])


@pytest.mark.parametrize("text,lo", [("minimum 4 years experience", 4), ("at least five years", 5), ("6 or more years", 6), ("10+ yrs", 10)])
def test_years_phrasings(text, lo):
    y = next(r for r in B.parse_rules(f"Java engineer in Pune, {text}.")["requirements"] if r["kind"] == "years")
    assert y["min"] == lo


def test_hybrid_does_not_promote_alternative_backgrounds():
    out = {"role": "sre", "requirements": [{"kind": "skill", "strength": "must", "any_of": ["devops_engineer"]}]}
    s = B.parse(BRIEFS["b5_transferable"], llm=ScriptedLLM([out]))
    assert "skill:devops_engineer" not in ids(s)
