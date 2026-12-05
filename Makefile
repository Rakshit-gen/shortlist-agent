PY := .venv/bin/python

setup:  # uses uv when installed, plain venv + pip otherwise (needs Python 3.12)
	if command -v uv >/dev/null; then uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements.txt; \
	else python3.12 -m venv .venv && $(PY) -m pip install -q -r requirements.txt; fi

test:
	$(PY) -m pytest

eval:
	$(PY) -m eval.run_eval --runs 20

demo:
	$(PY) scripts/run_briefs.py

serve:
	$(PY) -m uvicorn agent.api:app --port 8000

mcp-demo:
	$(PY) scripts/mcp_client_demo.py

.PHONY: setup test eval demo serve mcp-demo

run:  # make run BRIEFS=path/to/briefs.json [PROFILES=path/to/profiles.json]
	$(PY) scripts/run_unseen.py --briefs $(BRIEFS) $(if $(PROFILES),--profiles $(PROFILES))
