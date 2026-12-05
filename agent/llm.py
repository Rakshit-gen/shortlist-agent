"""OpenAI-compatible JSON client with budgets, retries and cost accounting.

Settings (env): LLM_BASE_URL, LLM_MODEL, LLM_API_KEY,
LLM_ENABLED=1 (required to make any call), LLM_PRICE_IN_PER_M /
LLM_PRICE_OUT_PER_M (USD per million tokens, for cost reporting),
LLM_REASONING_EFFORT (optional, for reasoning models).
When disabled, callers use their rule-based path.
"""
import json
import os
import re
import time


def load_dotenv(path=".env"):
    """Tiny .env reader so the repo runs without python-dotenv. Real env vars win."""
    try:
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    except FileNotFoundError:
        pass


class LLM:
    spent_usd = 0.0  # across every client in this process

    def __init__(self, base_url=None, model=None, api_key=None):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL")
        self.model = model or os.environ.get("LLM_MODEL")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.price_in = float(os.environ.get("LLM_PRICE_IN_PER_M", 0))
        self.price_out = float(os.environ.get("LLM_PRICE_OUT_PER_M", 0))
        # Hard ceiling for the whole process, on top of the per-run budget.
        self.max_usd_total = float(os.environ.get("LLM_MAX_USD_TOTAL", 0.25))
        self.effort = os.environ.get("LLM_REASONING_EFFORT", "low" if "gpt-oss" in (self.model or "") else "")
        # Off unless explicitly switched on, so a key sitting in .env never spends by accident.
        self.enabled = bool(self.base_url and self.model and self.api_key) and os.environ.get("LLM_ENABLED") == "1"
        self._client = None

    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=60, max_retries=0)
        return self._client

    def _call(self, messages, max_tokens):
        kw = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
              "response_format": {"type": "json_object"}}
        if self.effort:
            kw["extra_body"] = {"reasoning_effort": self.effort}
        return self.client().chat.completions.create(**kw)

    def json(self, system, user, purpose="", run=None, max_tokens=600):
        """Return a dict, or None when disabled, over budget, failing or malformed."""
        if not self.enabled:
            return None
        if LLM.spent_usd >= self.max_usd_total:
            if run is not None:
                run.event("llm_skipped", purpose, output=f"process spend cap {self.max_usd_total} USD reached")
            return None
        if run is not None and not run.llm_allowed():
            run.event("llm_skipped", purpose, output="budget exhausted, using rules")
            return None
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                resp = self._call(messages, max_tokens)
            except Exception as e:  # network, 429, 5xx
                ms = (time.perf_counter() - t0) * 1000
                if run is not None:
                    run.event("llm_error", purpose, output=f"{type(e).__name__}: {str(e)[:200]}", ms=ms)
                if attempt < 2 and re.search(r"429|rate|timeout|5\d\d|connection", str(e), re.I):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return None
            ms = (time.perf_counter() - t0) * 1000
            u = resp.usage
            tin, tout = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
            cost = tin * self.price_in / 1e6 + tout * self.price_out / 1e6
            LLM.spent_usd += cost
            text = (resp.choices[0].message.content or "").strip()
            data = parse_json(text)
            if run is not None:
                run.add_llm(tin, tout, cost)
                run.event("llm_call", purpose, input={"chars": len(user)}, output=text[:400],
                          ms=ms, tokens_in=tin, tokens_out=tout, cost_usd=round(cost, 6),
                          ok=data is not None)
            if data is not None:
                return data
            messages = messages + [{"role": "assistant", "content": text[:2000]},
                                   {"role": "user", "content": "That was not valid JSON. Reply with the JSON object only."}]
        return None


def parse_json(text):
    """Accept bare JSON or JSON wrapped in prose / code fences. Only dicts count."""
    for candidate in (text, *re.findall(r"\{.*\}", text or "", re.S)):
        try:
            d = json.loads(candidate)
            if isinstance(d, dict):
                return d
        except (json.JSONDecodeError, TypeError):
            continue
    return None


class ScriptedLLM:
    """Test double: returns queued responses (dicts, raw strings, or exceptions)."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.enabled = True
        self.calls = []

    def json(self, system, user, purpose="", run=None, max_tokens=600):
        self.calls.append(purpose)
        if run is not None and not run.llm_allowed():
            run.event("llm_skipped", purpose, output="budget exhausted, using rules")
            return None
        r = self.responses.pop(0) if self.responses else None
        if run is not None:
            run.add_llm(100, 20, 0.0)
            run.event("llm_call", purpose, output=str(r)[:200], tokens_in=100, tokens_out=20)
        if isinstance(r, Exception):
            return None
        if isinstance(r, str):
            return parse_json(r)
        return r
