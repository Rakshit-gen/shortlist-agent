import subprocess
import sys

import pytest

from agent.agent import Agent, new_state
from agent.tools import McpTools, ToolError

from .conftest import BRIEFS, ROOT


@pytest.fixture(scope="module")
def mcp_tools(tmp_path_factory):
    t = McpTools(env={"DB_PATH": str(tmp_path_factory.mktemp("mcp") / "runs.db")})
    yield t
    t.close()


def test_mcp_server_lists_and_serves_tools(mcp_tools):
    assert set(mcp_tools.tool_names) == {"search_profiles", "read_profile", "save_shortlist"}
    hits = mcp_tools.search_profiles("rust firmware", cities=["pune"], limit=3)["results"]
    assert hits and all(h["city"] == "Pune" for h in hits)
    p = mcp_tools.read_profile(hits[0]["id"])["profile"]
    assert p["id"] == hits[0]["id"] and "removed_text" not in p
    with pytest.raises(ToolError, match="no run"):
        mcp_tools.save_shortlist("run_missing")


def test_agent_runs_through_mcp(mcp_tools):
    s = new_state(BRIEFS["b4_hard"], "b4_hard")
    Agent(mcp_tools).start(s)
    assert s["status"] == "awaiting_approval" and s["result"]["qualified"]


def test_independent_client_script():
    out = subprocess.run([sys.executable, "scripts/mcp_client_demo.py"], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert out.returncode == 0, out.stderr[-500:]
    assert "tools: ['search_profiles', 'read_profile', 'save_shortlist']" in out.stdout
    assert "save_shortlist -> ERROR:" in out.stdout
