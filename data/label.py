"""Apply RUBRIC.md to gen_record.json and write labels.json (30 profiles per brief)."""
import hashlib
import json
import pathlib
import random

D = pathlib.Path(__file__).parent
AS_OF = 2026 * 12 + 11
ORDER = {"not_met": 0, "unknown": 1, "met": 2}


def R(kind, strength, **kw):
    r = {"kind": kind, "strength": strength, **kw}
    r["id"] = req_id(r)
    return r


def req_id(r):
    if r["kind"] == "skill":
        return "skill:" + "|".join(sorted(r["any_of"]))
    if r["kind"] in ("exclusion", "company_type"):
        return f"{r['kind']}:{r['value']}"
    return r["kind"]


# Gold requirements per brief. b2 and b5 are the clarified versions (see "clarified").
GOLD = {
    "b1_clear": {"family": ["backend_java", "backend_kotlin", "backend_go", "fullstack"], "reqs": [
        R("skill", "must", any_of=["java"]), R("skill", "must", any_of=["kafka"]),
        R("location", "must", any_of=["bengaluru"]), R("years", "must", min=5, max=8),
        R("company_type", "prefer", value="product"), R("skill", "prefer", any_of=["distributed_systems"])]},
    "b2_vague": {"family": ["data_analyst", "data_scientist", "data_engineer"],
                 "clarified": "Data analyst for the growth team. Must have SQL, Python and A/B testing. Bengaluru or remote, 3+ years. Tableau is a plus.",
                 "reqs": [R("skill", "must", any_of=["sql"]), R("skill", "must", any_of=["python"]),
                          R("skill", "must", any_of=["ab_testing"]), R("location", "must", any_of=["bengaluru", "remote"]),
                          R("years", "must", min=3), R("skill", "prefer", any_of=["tableau"])]},
    "b3_complex": {"family": ["ml_engineer", "ml_researcher", "data_scientist"], "reqs": [
        R("skill", "must", any_of=["python"]), R("skill", "must", any_of=["production_ml"]),
        R("skill", "must", any_of=["aws", "gcp"]), R("leadership", "must", min=3),
        R("location", "must", any_of=["hyderabad", "remote"]), R("years", "must", min=8),
        R("exclusion", "must", value="research_only"), R("skill", "prefer", any_of=["recommender"])]},
    "b4_hard": {"family": ["embedded", "rust_backend"], "reqs": [
        R("skill", "must", any_of=["rust"]), R("skill", "must", any_of=["firmware"]),
        R("skill", "must", any_of=["iso26262"]), R("location", "must", any_of=["pune"]),
        R("years", "must", min=6)]},
    "b5_transferable": {"family": ["sre", "devops", "sysadmin"],
                        "clarified": "Kubernetes can be learned on the job. Must have production Linux and an infrastructure-as-code tool (Terraform, Pulumi, CloudFormation or Ansible). Bengaluru or remote, 4+ years.",
                        "reqs": [R("skill", "must", any_of=["linux"]),
                                 R("skill", "must", any_of=["terraform", "pulumi", "cloudformation", "ansible"]),
                                 R("location", "must", any_of=["bengaluru", "remote"]), R("years", "must", min=4),
                                 R("skill", "prefer", any_of=["kubernetes"]), R("skill", "prefer", any_of=["terraform"])]},
}


def skill_status(rec, skill):
    best, mentioned = "not_met", False
    for j in rec["jobs"]:
        end = j["end"] if j["end"] is not None else AS_OF
        recent = end >= AS_OF - 60
        for m in j["mentions"]:
            if m["skill"] != skill:
                continue
            mentioned = True
            if m["depth"] == "strong":
                s = "unknown" if not j["valid"] else "met" if recent else "not_met"
            elif m["depth"] == "weak":
                s = "unknown" if recent and j["valid"] else "not_met"
            else:
                s = "not_met"
            best = max(best, s, key=ORDER.get)
    if not mentioned and (skill in rec["listed"] or skill in rec["claims"]):
        best = "unknown"
    return best


def years_value(rec):
    span = None
    if rec["jobs"]:
        first = min(min(j["start"], j["end"] if j["end"] is not None else AS_OF) for j in rec["jobs"])
        span = (AS_OF - first) / 12
    stated = rec["stated_years"]
    if stated is None:
        return span
    if span is not None and abs(stated - span) > 2:
        return None
    return stated


def status(rec, r):
    k = r["kind"]
    if k == "skill":
        return max((skill_status(rec, s) for s in r["any_of"]), key=ORDER.get)
    if k == "location":
        return "unknown" if rec["city"] is None else "met" if rec["city"] in r["any_of"] else "not_met"
    if k == "years":
        y = years_value(rec)
        if y is None:
            return "unknown"
        ok = y >= r.get("min", 0) - .5 and y <= r.get("max", 99) + .5
        return "met" if ok else "not_met"
    if k == "leadership":
        if any((j["lead_n"] or 0) >= r["min"] for j in rec["jobs"]):
            return "met"
        if any(w in j["title"].lower() for j in rec["jobs"] for w in ("lead", "manager", "head")):
            return "unknown"
        return "not_met"
    if k == "exclusion":
        return "not_met" if rec["research_only"] else "met"
    if k == "company_type":
        return "met" if rec["jobs"] and rec["jobs"][-1]["type"] == r["value"] else "not_met"
    raise ValueError(k)


def relevance(rec, reqs):
    must = [status(rec, r) for r in reqs if r["strength"] == "must"]
    if "not_met" in must:
        return 0
    if "unknown" in must:
        return 1
    prefs = [status(rec, r) == "met" for r in reqs if r["strength"] == "prefer"]
    return 3 if prefs and sum(prefs) * 2 >= len(prefs) else 2


def main():
    recs = json.loads((D / "gen_record.json").read_text())
    rng = random.Random(11)
    out = {"as_of": "2026-12", "labeller": "rubric applied to generator record (data/label.py)", "briefs": {}}
    for bid, g in GOLD.items():
        rel = {pid: relevance(r, g["reqs"]) for pid, r in recs.items()}
        good = sorted(p for p in rel if rel[p] >= 2)
        near = sorted(p for p in rel if rel[p] <= 1 and recs[p]["role"] in g["family"])
        chosen = rng.sample(good, min(10, len(good)))
        prov = [p for p in near if rel[p] == 1]
        chosen += prov[:10]
        rest_near = [p for p in near if rel[p] == 0]
        chosen += rng.sample(rest_near, min(10 - len(prov[:10]), len(rest_near)))
        rest = sorted(set(recs) - set(chosen))
        chosen += rng.sample(rest, 30 - len(chosen))
        labels = []
        for pid in sorted(chosen):
            h = int(hashlib.sha1((bid + pid).encode()).hexdigest(), 16)
            labels.append({"profile_id": pid, "relevance": rel[pid], "split": "holdout" if h % 3 == 0 else "tune",
                           "must": {r["id"]: status(recs[pid], r) for r in g["reqs"] if r["strength"] == "must"}})
        out["briefs"][bid] = {"requirements": g["reqs"], "clarified": g.get("clarified"),
                              "all_relevant": sorted(p for p in rel if rel[p] >= 2), "labels": labels}
        print(bid, "qualified in pool:", len(good), "| labelled rel counts:",
              {k: sum(l["relevance"] == k for l in labels) for k in range(4)},
              "| holdout:", sum(l["split"] == "holdout" for l in labels))
    (D / "labels.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
