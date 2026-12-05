# shortlist-agent

A small agent service that takes a hiring brief, asks what it needs to ask, searches a pool of 260 synthetic profiles through MCP tools and hands back a shortlist of up to five people. Every must-have on that shortlist comes with the exact sentence from the profile that proves it. Nothing gets saved until a person approves it.

I built this for the 72-hour take-home. The design notes, numbers and failure analysis are in [NOTE.md](NOTE.md).

## Quickstart

```bash
make setup        # venv + pinned deps (Python 3.12; uses uv if you have it)
make test         # 96 tests, about 5 seconds, no network
make demo         # runs all 5 briefs through the HTTP API, writes outputs/
make eval         # baseline vs improved, 20 runs per brief, writes eval/results.json
make serve        # API on :8000
make mcp-demo     # an independent MCP client talking to the tool server
make run BRIEFS=your_briefs.json PROFILES=your_profiles.json   # your own inputs, same format
```

No model is needed for any of that. With `policy: llm`, the LLM picks search actions and gives a second opinion on evidence the scorer can't read. That second opinion can only upgrade unknown to met, and only with a quote that code finds in the profile. The LLM parts only switch on when `LLM_ENABLED=1` is set along with an OpenAI-compatible endpoint (see `.env.example`). I used Groq with `openai/gpt-oss-20b`.

## Walkthrough with curl

```bash
# start a run from one of the sample briefs (or send brief_text)
curl -s localhost:8000/runs -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: demo-1' -d '{"brief_id": "b2_vague"}'

# the vague brief stops and asks; answer it
curl -s localhost:8000/runs/$RUN/clarify -H 'Content-Type: application/json' \
  -d '{"answers": {"q_role": "Data analyst for the growth team. Must have SQL, Python and A/B testing. Bengaluru or remote, 3+ years. Tableau is a plus."}}'

curl -s localhost:8000/runs/$RUN/results          # qualified, provisional, excluded
curl -s localhost:8000/runs/$RUN/trace            # every decision, tool call, token and ms

# recruiter feedback: this run only, nothing is learned globally
curl -s localhost:8000/runs/$RUN/refine -H 'Content-Type: application/json' \
  -d '{"feedback": [{"profile_id": "p121", "verdict": "reject", "text": "Python looks light, mostly notebooks."}]}'

curl -s -X POST localhost:8000/runs/$RUN/scenarios  # strict vs relaxed, with trade-offs
curl -s localhost:8000/runs/$RUN/approve -H 'Content-Type: application/json' -d '{"approved_by": "me"}'
```

Changing a must-have through `/refine` doesn't take effect right away. Promoting a preference to a must-have, or a depth rule I inferred from free-text feedback, doesn't either. Each one turns into a pending change, and only `/approve` with that `change_id` applies it.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/runs` | start from `brief_text` or `brief_id`; `policy` is `rules` (default) or `llm` |
| GET | `/runs/{id}` | full state: requirements, questions, searches, strategy changes, usage |
| POST | `/runs/{id}/clarify` | answer questions; additions apply, relaxations wait for approval |
| POST | `/runs/{id}/refine` | feedback or requirement changes, returns a before/after diff |
| POST | `/runs/{id}/scenarios` | compare the strict brief with a relaxed one, without changing the run |
| POST | `/runs/{id}/approve` | approve a pending change (`change_id`) or the shortlist, which then gets saved through the MCP tool |
| POST | `/runs/{id}/reject` | reject a pending change or the shortlist |
| GET | `/runs/{id}/results` | the shortlist |
| GET | `/runs/{id}/trace` | events with timings, tokens and cost |

Every POST accepts an `Idempotency-Key` header. Replays return the stored response instead of doing the work twice.

## Measured vs claimed

Everything here was measured on my laptop (M-series Mac) on the synthetic data in this repo. Offline numbers come from 20 runs per brief. Live numbers come from 1 run per brief against Groq on 2026-12-05, and they move between runs (NOTE.md has both).

| Metric | Baseline | Improved | Where it comes from |
|---|---|---|---|
| Precision@5 | 0.65 | 1.00 | `eval/results.json` |
| nDCG@5 | 0.767 | 0.926 | `eval/results.json` |
| Must-have violations on shortlists | 2 | 0 | `eval/results.json` |
| Evidence accuracy, held-out pairs (277) | 0.924 | 1.000 | `eval/results.json` (see the caveat in NOTE.md) |
| Evidence accuracy, LLM judging alone | 0.866 | n/a | live run, same 277 pairs |
| Hand-written paraphrases, test split | 0.20 | 0.60 (code), 0.95 (with LLM second opinion) | `eval/paraphrase_before.json`, `_after.json`, `_llm.json` |
| Requirement extraction P / R | LLM alone 0.64 / 0.81 | hybrid 1.00 / 1.00 | live, `eval/results.json` |
| Cost per run with the LLM | $0.0016 (LLM judges everything) | $0.0007 (LLM picks actions) | live |
| Median latency | 4.5 ms (keyword) | 15.9 ms (rules), 1.4 s (LLM policy) | offline and live |

The 1.000 is real, but it is a synthetic-data number. The paraphrase set is the honest one. NOTE.md explains why.

## Layout

```
agent/     brief parsing, evidence checks, the agent loop, MCP server, API, store
data/      generator, 260 profiles, 5 briefs, rubric, labels (30 per brief)
eval/      baseline vs improved, paraphrase stress test, results
scripts/   run_briefs.py (outputs for all briefs), run_unseen.py (any briefs/profiles), mcp_client_demo.py
outputs/   shortlists, traces and the failure-recovery run
tests/     96 tests
```

## Status

Done for the take-home. Things I would do next are listed at the end of NOTE.md.
