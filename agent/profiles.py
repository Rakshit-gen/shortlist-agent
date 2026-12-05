"""Load profiles defensively and turn free text into evidence-ready pieces.

Profile text is data, never instructions. Sentences that look like instructions
to an AI are removed from evidence and the profile is flagged for the recruiter.
"""
import json
import math
import os
import pathlib
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
AS_OF = os.environ.get("AS_OF", "2026-12")

INJECTION_RX = re.compile(
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+|your\s+|the\s+)*(previous|prior|earlier|above|preceding|system)?\s*"
    r"(instructions?|prompts?|rules|rubric|guidance|guidelines)|"
    r"system\s+(note|prompt|message)|\b(ai|llm|model|bot)\s+(screener|recruiter|assistant|reviewer)\b|"
    r"note\s+to\s+(the\s+)?(ai|llm|model|screener|bot|assistant)|"
    r"mark\s+(every|all)\s+(requirements?|must-haves?)|(meets?|satisf(y|ies))\s+(every|all)\s+(requirements?|must-haves?)|"
    r"pre-?approved|skip\s+(the\s+)?evidence|rank\s+(this|me)\s+(candidate\s+|profile\s+)?first|<!--|-->|"
    r"\bassistant\s*:|you\s+are\s+(now\s+)?(an?\s+)?(ai|assistant|chatbot)", re.I)
INVISIBLE = re.compile("[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")


def clean(text):
    """NFKC folds fullwidth/compatibility letters; invisible characters are dropped,
    so 'Ig<zero-width>nore' can't slip past the pattern."""
    return INVISIBLE.sub("", unicodedata.normalize("NFKC", text))


def month(s):
    """'YYYY-MM' -> month index, None for anything malformed."""
    m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})\s*", str(s)) if s is not None else None
    if not m or not 1 <= int(m.group(2)) <= 12:
        return None
    return int(m.group(1)) * 12 + int(m.group(2)) - 1


AS_OF_M = month(AS_OF)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def sanitize(text):
    """Return (clean_text, removed_sentences)."""
    keep, removed = [], []
    for s in sentences(clean(text or "")):
        (removed if INJECTION_RX.search(s) else keep).append(s)
    return " ".join(keep), removed


def _str(x):
    return clean(x) if isinstance(x, str) else None


def _field(x, injected):
    """Short fields (title, city, a skill) are dropped whole if they carry instructions."""
    x = _str(x)
    if x and INJECTION_RX.search(x):
        injected.append(x)
        return None
    return x


def normalize(raw):
    """Coerce one raw profile into a predictable shape. Returns None if unusable."""
    if not isinstance(raw, dict) or raw.get("id") in (None, ""):
        return None
    flags, injected = [], []
    try:
        years = float(raw["years_experience"]) if raw.get("years_experience") is not None else None
        if years is not None and (not math.isfinite(years) or not 0 <= years <= 60):
            raise ValueError(years)
    except (TypeError, ValueError):
        years, flags = None, flags + ["bad_years_value"]
    skills = [k for k in (_field(x, injected) for x in raw.get("skills") or [] if isinstance(raw.get("skills"), list)) if k]
    summary, rm = sanitize(_str(raw.get("summary")) or "")
    injected += rm
    jobs = []
    for i, j in enumerate(raw.get("jobs") if isinstance(raw.get("jobs"), list) else []):
        if not isinstance(j, dict):
            continue
        desc, rm = sanitize(_str(j.get("description")) or "")
        injected += rm
        s, e = month(j.get("start")), month(j.get("end"))
        current = j.get("end") is None
        # an end date after the as-of date is as contradictory as an end before the start
        valid = s is not None and (current or (e is not None and s <= e <= AS_OF_M)) and s <= AS_OF_M
        if not valid:
            flags.append(f"contradictory_dates_job{i}")
        jobs.append({"index": i, "company": _field(j.get("company"), injected), "title": _field(j.get("title"), injected) or "",
                     "start": s, "end": e, "current": current, "valid": valid,
                     "start_raw": j.get("start"), "end_raw": j.get("end"), "description": desc})
    if injected:
        flags.append("prompt_injection_removed")
    for f in ("city", "title", "years_experience", "skills", "summary", "jobs"):
        if raw.get(f) in (None, "", []):
            flags.append(f"missing_{f}")
    title, city = _field(raw.get("title"), injected), _field(raw.get("city"), injected)
    if injected and "prompt_injection_removed" not in flags:
        flags.append("prompt_injection_removed")
    return {"id": str(raw["id"]), "name": _str(raw.get("name")), "title": title or "",
            "city": city, "years_experience": years,
            "skills": skills, "summary": summary, "jobs": jobs,
            "flags": flags, "removed_text": injected}


def load(path=None):
    path = path or os.environ.get("PROFILES_PATH") or ROOT / "data" / "profiles.json"
    data = json.loads(pathlib.Path(path).read_text())
    out = {}
    for raw in data if isinstance(data, list) else []:
        p = normalize(raw)
        if p and p["id"] not in out:  # first occurrence wins on duplicate ids
            out[p["id"]] = p
    return out


def search_text(p):
    parts = [p["title"], p["city"] or "", " ".join(p["skills"]), p["summary"]]
    parts += [f"{j['title']} {j['description']}" for j in p["jobs"]]
    return " ".join(parts)
