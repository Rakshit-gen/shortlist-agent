# Labelling rubric

Written before any tuning. As-of date: **2026-12**. Labels judge what a careful
recruiter can conclude from the profile text, not what the person "really" knows.

## Must-have skill (a requirement can be "any of" several skills)

| Status | When |
|---|---|
| met | A job description shows hands-on use (built, owned, led, implemented, shipped, wrote, ran) in a job with valid dates that ended within the last 5 years (on or after 2021-12) or is current. |
| unknown | The only hands-on evidence is in a job with contradictory dates, OR the only recent mention is shallow (exposure, assisted, training), OR the skill is only claimed in the skills list or summary. |
| not met | No mention, or only negated ("evaluated X but chose Y", "did not work on X"), only observed ("worked with the team that ran X"), only adjacent skills, or hands-on use that ended more than 5 years ago with nothing recent. |

For "any of" requirements the best status across the options wins (met > unknown > not met).

## Location
met if the profile city is one the brief accepts (remote counts only when the brief says remote is fine); unknown if the city is missing; not met otherwise.

## Years of experience
Use the stated years when present and within 2 years of the job history span; use the span when stated years are missing; unknown when they disagree by more than 2 years or when neither exists. A range like 5-8 is checked with 0.5 years of tolerance on each end.

## Leadership ("led a team of at least N")
met if a job says it led or managed a team of N or more; unknown if the title says lead or manager but no team size is given; not met otherwise.

## Exclusion ("no pure research profiles")
not met if every job is a research role and nothing describes production deployment; met otherwise.

## Overall relevance (per brief)
- 3: every must-have met and at least half the preferences met
- 2: every must-have met
- 1: no must-have failed, at least one unknown (provisional)
- 0: at least one must-have not met

## Selection and split
30 profiles per brief, chosen before tuning: up to 10 with relevance 2-3, up to 10 near misses
(same role family, relevance 0-1), the rest random. A profile goes to the held-out third
when `sha1(brief_id + profile_id) % 3 == 0`. Held-out labels are never used to fit or tune.

## Who labelled
A script (data/label.py) drafted the labels by applying this rubric to the generator's own
record of what it rendered. I then checked all 150 by hand against this rubric, reading each
profile, before any tuning. I didn't change any. See the engineering note for what that means
for the results.
