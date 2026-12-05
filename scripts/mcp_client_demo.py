"""Independent MCP client: starts the server over stdio and calls each tool.

python scripts/mcp_client_demo.py [run_id]

With a run_id that a human approved, save_shortlist succeeds; without one it
shows the server refusing to save.
"""
import asyncio
import json
import pathlib
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = pathlib.Path(__file__).resolve().parent.parent


def text(res):
    return "".join(getattr(c, "text", "") for c in res.content)


async def main(run_id):
    params = StdioServerParameters(command=sys.executable, args=["-m", "agent.mcp_server"], cwd=str(ROOT))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = await s.list_tools()
        print("tools:", [t.name for t in tools.tools])

        res = await s.call_tool("search_profiles", {"query": "rust firmware iso 26262", "cities": ["pune"], "limit": 3})
        hits = json.loads(text(res))["results"]
        print("search_profiles ->", hits)

        res = await s.call_tool("read_profile", {"profile_id": hits[0]["id"]})
        p = json.loads(text(res))["profile"]
        print("read_profile ->", p["id"], p["title"], p["city"], f"{len(p['jobs'])} jobs, flags={p['flags']}")

        res = await s.call_tool("save_shortlist", {"run_id": run_id or "run_does_not_exist"})
        print("save_shortlist ->", "ERROR:" if res.is_error else "OK:", text(res))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
