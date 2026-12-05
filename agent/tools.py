"""The three tools: search_profiles, read_profile, save_shortlist.

LocalTools runs them in-process. McpTools calls the same tools on the MCP
server over stdio, so the agent can run against either (TOOLS=mcp).
"""
import asyncio
import concurrent.futures
import json
import os
import sys
import threading

from . import profiles as P
from .search import Index
from .store import Store


class ToolError(Exception):
    pass


class LocalTools:
    def __init__(self, profiles=None, store=None):
        self.profiles = profiles if profiles is not None else P.load()
        self.index = Index(self.profiles)
        self.store = store or Store()

    def search_profiles(self, query, cities=None, limit=20, offset=0):
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string")
        limit = max(1, min(int(limit), 50))
        hits = self.index.search(query, cities=set(cities) if cities else None, limit=limit, offset=max(0, int(offset)))
        return {"results": [{"id": pid, "title": self.profiles[pid]["title"], "city": self.profiles[pid]["city"],
                             "score": s} for pid, s in hits]}

    def read_profile(self, profile_id):
        p = self.profiles.get(str(profile_id))
        if p is None:
            raise ToolError(f"no profile {profile_id}")
        # removed instruction-like text is reported as a count, never echoed back
        return {"profile": {k: v for k, v in p.items() if k != "removed_text"},
                "removed_instruction_like_sentences": len(p["removed_text"])}

    def save_shortlist(self, run_id):
        state = self.store.get(run_id)
        if state is None:
            raise ToolError(f"no run {run_id}")
        if state.get("status") != "approved":
            raise ToolError(f"run {run_id} is '{state.get('status')}'; a human must approve the shortlist before it is saved")
        out = P.ROOT / "outputs" / "shortlists"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{run_id}.json"
        path.write_text(json.dumps({"run_id": run_id, "brief": state["brief_text"],
                                    "requirements": state["spec"]["requirements"],
                                    "shortlist": state["result"]["qualified"],
                                    "approved_at": state.get("approved_at")}, indent=1))
        return {"saved": str(path.relative_to(P.ROOT))}

    def close(self):
        pass


class McpTools:
    """Sync wrapper around an MCP stdio session running on a background loop."""

    def __init__(self, env=None):
        self.env = {**os.environ, **(env or {})}
        self.loop = asyncio.new_event_loop()
        self.ready = concurrent.futures.Future()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.main = asyncio.run_coroutine_threadsafe(self._main(), self.loop)
        self.ready.result(timeout=60)

    async def _main(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        params = StdioServerParameters(command=sys.executable, args=["-m", "agent.mcp_server"], env=self.env, cwd=str(P.ROOT))
        self.q = asyncio.Queue()
        try:
            async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
                await s.initialize()
                self.tool_names = [t.name for t in (await s.list_tools()).tools]
                self.ready.set_result(True)
                while (item := await self.q.get()) is not None:
                    name, args, fut = item
                    try:
                        fut.set_result(await s.call_tool(name, args))
                    except Exception as e:
                        fut.set_exception(e)
        except Exception as e:
            if not self.ready.done():
                self.ready.set_exception(e)
            raise

    def _call(self, name, args):
        fut = concurrent.futures.Future()
        self.loop.call_soon_threadsafe(self.q.put_nowait, (name, args, fut))
        res = fut.result(timeout=60)
        text = "".join(getattr(c, "text", "") for c in res.content)
        if getattr(res, "is_error", None) or getattr(res, "isError", False):
            raise ToolError(text)
        return json.loads(text)

    def search_profiles(self, query, cities=None, limit=20, offset=0):
        return self._call("search_profiles", {"query": query, "cities": cities, "limit": limit, "offset": offset})

    def read_profile(self, profile_id):
        return self._call("read_profile", {"profile_id": profile_id})

    def save_shortlist(self, run_id):
        return self._call("save_shortlist", {"run_id": run_id})

    def close(self):
        self.loop.call_soon_threadsafe(self.q.put_nowait, None)
        try:
            self.main.result(timeout=10)
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
