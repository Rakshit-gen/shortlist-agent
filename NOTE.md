# Engineering note

This covers how I built the shortlist agent, what I measured, where it broke, and what I would change for real traffic. All numbers come from `eval/results.json`, `eval/paraphrase_*.json` and `outputs/`, and you can regenerate them with `make eval` and `make demo`.

## 1. Architecture

```
  recruiter / client
         |
         v
  +---------------- FastAPI (agent/api.py) -----------------+
  |  idempotency keys, per-run lock, optimistic versioning  |
  +------------------------------+--------------------------+
                                 |  load state / save state
                                 v                      +------------------+
  +------------------- Agent (agent/agent.py) ------+   | SQLite store     |
  |                                                 |<->| runs, idem       |
  |  parse brief -----> questions? --> wait         |   +------------------+
  |     (rules, optional LLM hybrid)                |
  |                                                 |
  |  loop until a stop condition:                   |
  |    allowed = actions valid in this state        |
  |    pick one   (rules policy, or LLM policy      |
  |                validated against allowed)       |
  |    execute    (tool call with retries)          |
  |    assess     (evidence checks, no LLM)         |
  |                                                 |
  |  second opinion (LLM policy only): one call on  |
  |    sentences the scorer couldn't read; it can   |
  |    only turn unknown into met, quote checked    |
  |                                                 |
  |  finalize -> qualified / provisional / excluded |
  +-------------------------+-----------------------+
                            |  MCP (stdio) or in-process
                            v
  +------------- MCP server (agent/mcp_server.py) ---------+
  |  search_profiles   BM25 over 260 profiles               |
  |  read_profile      sanitized (injection text removed)   |
  |  save_shortlist    refuses unless the run is approved   |
  +---------------------------------------------------------+
```

The API never touches profiles directly. Everything goes through the three tools, and `scripts/mcp_client_demo.py` is a separate client that uses only the raw MCP SDK. That proves the server stands on its own. Setting `TOOLS=mcp` makes the API go through the MCP server too, and `tests/test_mcp.py` runs a full agent loop that way.

## 2. State design

Each run is a single JSON document in SQLite, with a version number. Every human action loads it, applies one change and writes it back only if the version hasn't moved. Otherwise the request gets a 409 and the caller retries. A per-run lock in the process stops two requests from stepping on each other, and the version check covers multiple processes. The state holds the brief, the parsed spec, pending changes, the search history, the queue of unread profiles, every assessment (with quotes), strategy changes with what the agent saw when it made them, usage counters and the trace.

Statuses:

```
needs_clarification --clarify--> awaiting_approval --approve--> approved (saved via MCP)
                                   |        ^         \--reject--> rejected --refine--> awaiting_approval
                    refine/clarify |        | approve or reject the change
                    touches a must v        |
                                  needs_approval
```

The two human gates are explicit. You can't approve the shortlist while a must-have change is pending (the API returns 409). And `save_shortlist` checks the stored status itself instead of trusting the caller, so even a direct MCP client can't save an unapproved run.

Idempotency: any POST can carry an `Idempotency-Key`. The first response is stored against it, and a replay returns that stored response. Approving twice is also harmless, because the second call sees the approved status and returns the same saved path.

## 3. What the LLM does and what code does

I drew the line based on measurements, not on taste.

| Job | Who does it | Why |
|---|---|---|
| Parse the brief into requirements | rules parser, with the LLM as a gap filler (hybrid) | Alone, the LLM got P 0.64 to 0.80 and R 0.81 to 0.90 over two live runs. It invented skill names like `data_analytics\|data_science\|growth_analytics` and promoted preferences to must-haves. Hybrid got P 1.00 / R 1.00. |
| Decide met / not met / unknown | code: depth cues + logistic regression + a safety floor | Judging the same 277 held-out pairs, the LLM scored 0.866 to 0.870. The scorer was 1.000 on synthetic data and 0.60 on unseen paraphrases, with no false not-met. |
| Second opinion on what the scorer can't read | the LLM, boxed in by code | Only recent, plainly worded sentences the scorer left as unknown. The LLM must copy the sentence that proves hands-on use, and code checks that the quote exists in the profile and names the skill. It can turn unknown into met and nothing else. Paraphrase test half: 0.60 to 0.95. |
| Pick the next search action | rules by default, the LLM optionally, at branch points only | The LLM can only choose from the actions that are valid right now. Anything else falls back to rules and gets logged. |
| Buckets, quotes, approvals, budgets | always code | These are the things that must never be wrong or made up. |

So why not LLM-only? I ran that as a baseline: one search, then the LLM judges every candidate. It did worse on everything I measured. Over two live runs it got nDCG@5 0.607 to 0.749 vs 0.926, 1 to 2 must-have violations vs 0, cost $0.0016 vs $0.0007 per run, and took 3.4 to 3.8 s vs 1.6 to 1.9 s median. It also moves between runs even at temperature 0, which a shortlist shouldn't do. And its yes/no answers can't be traced back to a sentence the way the scorer's can.

Model choice: `openai/gpt-oss-20b` on Groq, with `reasoning_effort=low`. It is cheap ($0.17 in / $0.36 out per million tokens) and fast, and all 29 traced calls in `outputs/llm_policy` came back as valid JSON. Every call still goes through a parser that repairs once and then falls back to rules. The endpoint is plain OpenAI-compatible env config, so swapping models is a config change.

The second opinion is where the LLM earns its place. The scorer is precise on wording it knows and says unknown on wording it doesn't, which is safe but leaves recruiters a pile of phone calls. Reading Kafka is the backbone of my current project and I tune its partitions weekly as hands-on work is exactly what a language model is good at. So I send only those sentences, at most 8 per run in one call, after the search loop. The planner always leaves one call in the budget for it. Answers are cached on the run, so reassessing after feedback never pays twice. This is also the one place the LLM sees profile text. It gets the sentences after injection stripping, and a successful injection could at worst move one person from provisional to qualified, with the quoted sentence shown on their card and marked as LLM-read. It can never hide anyone.

The applied-AI part is the evidence scorer. The problem: decide whether a profile really shows a skill, not just mentions it. The representation: every mention of a skill becomes 14 features (depth cue such as owned or led or evaluated, recency, whether the job dates are valid, whether it only appears in the skills list, how many strong mentions there are, and so on). The baseline is a keyword substring match. The model is a logistic regression trained on the tune split only, in under a second on CPU. On held-out pairs the baseline gets 0.924 and the scorer gets 1.000.

## 4. Adaptive search

The rules policy starts narrow (must-have skills plus a city filter) and only widens when it observes too few qualified people. On the hard brief (b4, Rust firmware with ISO 26262 in Pune) it went like this:

1. First search: 18 results, 1 qualified after reading them.
2. Expand synonyms (rtos, bare metal, asil, functional safety): no new people.
3. Drop the city filter, since it can hide profiles with a missing or oddly written city: 15 new people.
4. Expand to adjacent skills (C, C++, IEC 61508): no new people. With nothing left to try, it stopped and said so: search space exhausted with 1 qualified.

Each change is stored with what the agent saw at that moment. The clear brief (b1) stops after one search because it reaches 5 qualified and the next batch adds none. A test checks that it doesn't widen needlessly.

The stop conditions are: target reached and the last batch added nobody, two empty searches in a row, nothing left to try, and the hard limits. Those are 16 steps per search phase (every human action starts a new phase, so a late change can still search), plus 10 LLM calls, 30k tokens and $0.05 for the whole run, and $0.25 per process. Callers can tighten those limits through the API, never raise them. The LLM policy also can't repeat a search that just found nobody new.

## 5. Scenario comparison and recruiter feedback

On b4, `/scenarios` compares the brief as written (A) with a relaxed one (B), where Rust also accepts C and C++, ISO 26262 also accepts IEC 61508, and Pune becomes a preference. A finds 1 qualified person. B finds 5. I re-check each of B's picks against A's own must-haves: 4 of them fail A, all on Rust (they have strong C or C++), and all 5 are already in Pune. So the trade-off is ramp-up on Rust, not relocation. The comparison runs on a copy and leaves the run unchanged. Applying B for real would mean changing must-haves, so that goes through the approval gate.

Recruiter feedback works on the current run only. A rejection such as Kafka work looks shallow, only one project turns into three things. The person is dropped and the product-company preference gets a boost, both right away. Requiring two strong Kafka mentions from everyone is my reading of a comment about one person, and it tightens a must-have, so it comes back as a pending change for the recruiter to approve. In the b2 demo the recruiter declines the same kind of rule for Python. Before I made that change, accepting it automatically had cut the shortlist from 5 to 1. The API returns a before/after diff along with anything waiting for approval. Nothing is learned globally, and a test confirms that a fresh run gives the same top candidate. That's the difference from model learning: feedback is a recorded, reversible instruction for one search. Turning it into training data would need someone to review it first, because one recruiter's opinion on one candidate is a noisy label.

## 6. Results

Offline: 20 runs per brief. Live: 1 run per brief on Groq, 2026-12-05.

| System | P@5 | R@5 | nDCG@5 | Violations | LLM calls / run | Tokens / run | Cost / run | Median / P95 latency |
|---|---|---|---|---|---|---|---|---|
| Baseline: one BM25 search + keyword judge | 0.65 | 0.83 | 0.767 | 2 | 0 | 0 | $0 | 4.5 / 9.6 ms |
| Improved: agent, rules policy | 1.00 | 1.00 | 0.926 | 0 | 0 | 0 | $0 | 15.9 / 27.4 ms |
| Baseline: one search + LLM judges each candidate | 0.66 | 0.78 | 0.749 | 1 | 10 | 8,004 | $0.0016 | 3.8 / 3.9 s |
| Improved: agent, LLM policy (hybrid parse, second opinion) | 1.00 | 1.00 | 0.926 | 0 | 4.8 | 3,062 | $0.0007 | 1.4 / 2.5 s |

Cost vs quality, the stretch goal: with an LLM in the loop, the improved agent costs 59% less per run than the LLM-judge baseline and uses 62% fewer tokens, while quality goes up (nDCG 0.749 to 0.926, violations 1 to 0). The rules policy gets the same quality for $0. Latency was measured on an M-series Mac, one process, local tools; the live rows include the network round trips to Groq.

The live rows are from the final code (`eval/results.json`). An earlier live run, before my last round of fixes, gave the LLM judge 0.607 nDCG and 2 violations, so treat single live runs as noisy. Evidence accuracy (per requirement, per candidate) on the same 277 held-out pairs: keyword 0.924, scorer 1.000, LLM judge 0.866. Requirement extraction: rules 1.00 / 1.00, LLM alone 0.64 / 0.81, hybrid 1.00 / 1.00.

Tool calls per run are about the same for both systems (31 vs 32). The agent's gain comes from reading the right profiles and judging them better, not from reading more.

## 7. Failure analysis

**What broke.** I wrote 40 sentences by hand in phrasing the generator never uses, such as sat in on the Kafka design reviews, or Kafka is my daily driver. Before the fix, the scorer got 20% of the test half right, and it marked 16 of 20 as not met. That is the worst kind of error for this product. A not-met removes the person from the shortlist, so a qualified candidate disappears and nobody ever sees why.

**Why.** There were two reasons. The depth-cue lexicon only knew the generator's verbs. And the training data had no plain mentions, so the model leaned on the skills list and treated anything it didn't recognize as weak.

**Fix.** I added a safety floor: if a recent, validly dated job mentions the skill and the depth cue isn't a negation or an observation, the answer can be unknown but never not met. Unknown sends the person to provisional with a to-verify note. I also widened the cue lexicon using only the dev half of the sentences.

**Result.** On the test half, accuracy went from 0.20 to 0.60, and false not-met went from 16 to 0. The 8 remaining misses are met judged as unknown, which costs a recruiter a phone call, not a lost candidate. I didn't tune on the test half. A test (`test_unfamiliar_wording_never_silently_excludes`) keeps it from regressing.

**Second fix, with the LLM.** Those 8 misses are what the second opinion is for. With it, the test half goes from 0.60 to 0.95 (live, `eval/paraphrase_llm.json`, $0.0003 for all 40 sentences). None of the 6 sentences that should stay unknown were upgraded. The one miss left is Java appears in the team stack, but my role was manual QA on the mobile app: the right answer is not met, and it stays unknown, because the LLM is never allowed to exclude anyone. On the five briefs it never fires, because my generator doesn't write wording the scorer can't read. That's why the brief numbers above don't move, and it's another sign the synthetic pool is too easy.

Two smaller failures turned up during the live runs, and both are fixed and tested:

- The LLM policy got stuck repeating `search` with nothing new on b4. It only managed 1 strategy change and never dropped the city filter. Now a search that just found nobody new leaves the allowed actions until the strategy changes. After that it made 3 strategy changes, same as the rules policy.
- The hybrid parse scored lower recall than rules alone. Answering a clarification couldn't upgrade an LLM-added preference into a must-have, and a skill group passed the grounding check when only one of its names appeared in the brief. It also turned DevOps engineers, named only as an alternative background, into a skill. All three are fixed, and hybrid is at 1.00 / 1.00.

After that I went looking for bugs on purpose. I fuzzed the API with malformed and out-of-order requests, and I fed the parser and the evidence checks phrasings and data the generator never makes. Every fix below has a regression test:

| Area | Bug | Fix |
|---|---|---|
| Human gates | promoting a preference to a must-have applied right away | goes through approval like any must-have change |
| Human gates | a change could be approved after the shortlist was saved; you could reject a run with no results; an empty shortlist could be approved | 409 in each case |
| API | 7 kinds of malformed body (wrong types, bad weights, unknown requirement ids) crashed with a 500 | validated, 422 with a message, nothing half-applied |
| API | reusing an Idempotency-Key with a different body silently replayed the old answer, and concurrent duplicates could both run | body fingerprint (422 on mismatch) and a per-key lock |
| API | a caller could raise the budget, e.g. `max_usd: 1000` | limits can only go down |
| Agent | the step limit counted across the whole run, so a change approved late got almost no steps to search with | step budget per search phase; money limits stay run-wide |
| Parser | No Python needed made Python a must-have | negated clauses are skipped and noted |
| Parser | Java or Go lost Go; at least five years and minimum 4 years were not read; not from a services company was ignored | handled |
| Parser | a skill it can't check (COBOL) vanished, loosening the brief | flagged as unknown, asked about, and listed under to-verify on every card |
| Evidence | jobs with future dates counted as evidence, and a future start gave negative experience | treated as contradictory dates: unknown, never not met |
| Evidence | a skill named only in a job title was not met, while the same skill in the skills list was unknown | unknown, like any other claim |
| Evidence | impossible stated years (-0.9, NaN, 1e9) were used as is | flagged; they can confirm a pass but never exclude |
| Safety | injection text got past the filter with double spaces, zero-width characters, fullwidth letters or synonyms like disregard, and titles, skills and job titles were never checked | folded and stripped before matching, short fields checked too; still only the 3 planted injections are removed across all 260 profiles |
| Store | SQLite connections were never closed | closed after every operation |
| Eval | an offline eval run wiped the live LLM results | offline runs keep the live sections |

## 8. The data and its limits

**How I made it.** `data/generate.py` writes all 260 profiles and the 5 briefs from seeded Python templates (seed 7), with no LLM. About 70 profiles come from hand-written specs, so each brief has strong, near-miss and tricky candidates; the rest are random. The as-of date is 2026-12. The messy cases are planted on purpose: 11 profiles with contradictory or broken dates, missing fields (4 without skills, 4 without a title, 3 without a city, 2 without a summary, 2 without years, 1 without jobs), 3 prompt injections, city spellings like Bangalore and BLR, skill spellings like J2EE and core Java, stale experience that ended over six years ago, skills claimed only in the skills list, vague titles like Member of Technical Staff and Engineer II, descriptions that mention a skill but say someone else used it, and adjacent skills like Pulsar and RabbitMQ instead of Kafka. The 40 paraphrase sentences in `data/paraphrase_cases.json` I wrote by hand.

**Unseen inputs.** `make run BRIEFS=your_briefs.json PROFILES=your_profiles.json` runs any files in the same format through the API, with no scripted recruiter: it saves the clarifying questions, the shortlist with evidence, the scenario comparison and the trace for each brief. I checked it on 120 shuffled profiles with new ids and fields deleted at random, plus hand-written ones (an injection, an empty profile, unfamiliar wording) and the example brief from the assignment, which returned 5 qualified candidates. A test runs the same path.


- I generated the profiles and labels from the same templates, so the 1.000 evidence accuracy mostly shows that the scorer learned my generator. The paraphrase set (0.60 for code alone, 0.95 with the second opinion) is closer to what real profiles would get, and it's only 20 test sentences.
- A script drafted the labels by applying my rubric (`data/RUBRIC.md`) to the generator's hidden record, and then I checked all 150 by hand. I agreed with every one. That still means one labeller who started from a draft, which can anchor judgment. With more time I would have a second person label a sample blind and measure agreement.
- The splits are small. The b2 holdout has only 5 profiles, and b4 has exactly one fully qualified person in the pool, so nDCG on b4 swings a lot with a single rank.
- Live LLM numbers come from 1 run per brief, and two such runs already differed (LLM judge nDCG 0.607 vs 0.749). They show cost and latency well, but quality variance would need more runs.
- 260 profiles is tiny. BM25 latency here says nothing about 10M.

## 9. Scaling to 10M profiles and 1,000 concurrent users

- **Search:** move BM25 to OpenSearch or Elasticsearch, sharded, with city and years as filter fields. Add a vector index for paraphrase recall and merge the two result lists.
- **Evidence:** extract the mention features once at ingest time, not per request. Each profile stores its skill mentions with depth, recency and quotes. Assessing a candidate becomes a lookup plus a dot product, so a run that reads 40 profiles stays in milliseconds.
- **Runs:** keep the same JSON-per-run model, moved to Postgres (a jsonb column plus a version). The agent loop runs in workers fed by a queue. Each step is persisted, so a crashed worker resumes from the last saved step, and idempotency keys keep retries safe.
- **LLM:** with the rules policy as the default, most runs make zero LLM calls. Suppose 1,000 users each start a run per minute, about 17 runs a second, and they all used the LLM policy at 5 calls each. That's about 85 calls a second and roughly $40 an hour at today's prices. Per-tenant budgets, the existing per-run caps, caching of brief parses, and a queue in front of the provider's rate limit keep that bounded.
- **Safety:** injection stripping and the requirement whitelist already sit at the tool boundary, so they scale with it. In front of the saved shortlist I'd add an audit log of who approved what.

## 10. Assumptions

- The as-of date is December 2026, and recent means within the last 60 months.
- A must-have is met only with job evidence. A skill that appears only in the skills list counts as unknown.
- Years are counted from the first job start, with 0.5 years of tolerance. If the stated years and the dated jobs disagree by more than 2 years, the result is unknown.
- Only job-relevant fields affect ranking. Name and any other personal fields are ignored, and a test checks that.
- Location matches by city or remote, as the brief says. Relocation is a relaxation that needs approval.

## 11. What I would do next

- Get real anonymized profiles and have humans label them, then re-measure the paraphrase gap.
- Add an embedding retriever alongside BM25, and measure recall on the hard briefs.
- Run the live LLM eval with more runs per brief and a second model to compare.
- Build a small UI for the approval steps. Right now it's API only.
