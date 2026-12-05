"""Out-of-template check for the evidence scorer.

data/paraphrase_cases.json holds sentences I wrote by hand, in wording the
generator never uses. Each becomes a one-job profile (current job since
2022-01). dev cases may guide fixes; test cases are only measured.

python -m eval.paraphrase [dev|test|all]
With llm, unknowns get the same grounded second opinion the LLM policy uses.
"""
import json
import sys
from collections import Counter

from agent import evidence as E
from agent.profiles import ROOT, normalize


def case_profile(c):
    return normalize({"id": c["id"], "jobs": [{"company": "Acme", "title": "Engineer", "start": "2022-01", "end": None,
                                                "description": c["text"]}]})


def req_for(c):
    return {"kind": "skill", "any_of": [c["skill"]], "id": f"skill:{c['skill']}", "strength": "must"}


def run(split="all", verbose=True, llm=None):
    cases = [c for c in json.loads((ROOT / "data" / "paraphrase_cases.json").read_text()) if split == "all" or c["split"] == split]
    results = {c["id"]: E.check(case_profile(c), req_for(c)) for c in cases}
    if llm is not None:
        items = [{"id": c["id"], "req": req_for(c), "sentences": sents} for c in cases
                 if (sents := E.unclear_sentences(case_profile(c), req_for(c), results[c["id"]]))]
        ops = {}
        for i in range(0, len(items), 8):  # same batch size the agent uses
            ops.update(E.second_opinion(llm, items[i:i + 8]))
        results = {k: E.apply_second_opinion(r, ops.get(k), "jobs[0].description") for k, r in results.items()}
    ok, confusion = 0, Counter()
    for c in cases:
        got = results[c["id"]]["status"]
        ok += got == c["expect"]
        confusion[(c["expect"], got)] += 1
        if verbose and got != c["expect"]:
            print(f"  MISS {c['id']} expect={c['expect']:8s} got={got:8s} depth={E.depth(c['text']):8s} {c['text']}")
    false_not_met = sum(v for (e, g), v in confusion.items() if g == "not_met" and e != "not_met")
    res = {"split": split, "cases": len(cases), "accuracy": round(ok / len(cases), 3), "false_not_met": false_not_met,
           "confusion": {f"{e}->{g}": v for (e, g), v in sorted(confusion.items())}}
    if verbose:
        print(res)
    return res


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "dev")
