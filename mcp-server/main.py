"""Pluggable Deep Research MCP Server.

Serves each knowledge provider as an independent Streamable HTTP MCP plugin:
    /arxiv/mcp   — arXiv academic papers (free, read-only)
    /github/mcp  — GitHub repos & READMEs (free, read-only)
    /sec/mcp     — SEC EDGAR filings & XBRL facts (free, read-only)
    /tavily/mcp  — Tavily web search (paid, credit-capped)
    /mcp         — Unified legacy endpoint (all tools)
    /plugins     — JSON plugin manifest

Run:
    uv run mcp-start
"""

from __future__ import annotations

import os
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
from fastapi import FastAPI

from src.server import PLUGIN_MOUNTS, get_plugin_manifest, mcp

# Build each sub-app once so its Streamable HTTP session manager can be managed cleanly.
_unified_app = mcp.http_app(path="/mcp")
_mounted_apps = [(prefix, plugin.http_app(path="/mcp")) for prefix, plugin in PLUGIN_MOUNTS]


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(_unified_app.router.lifespan_context(_unified_app))
        for _, sub_app in _mounted_apps:
            await stack.enter_async_context(sub_app.router.lifespan_context(sub_app))
        yield


asgi_app = FastAPI(title="Deep Research MCP Plugin Server", lifespan=lifespan)


@asgi_app.get("/health")
def health():
    return {"status": "ok", "plugins": [p.lstrip("/") for p, _ in PLUGIN_MOUNTS]}


@asgi_app.get("/plugins")
def list_plugins():
    base_url = os.getenv("MCP_PUBLIC_BASE_URL", "http://localhost:8001")
    return {"plugins": get_plugin_manifest(base_url)}


for prefix, sub_app in _mounted_apps:
    asgi_app.mount(prefix, sub_app)

# Mount unified endpoint last so specific plugin prefixes take precedence.
asgi_app.mount("/", _unified_app)


def run_server() -> None:
    """Entry point invoked by `uv run mcp-start`."""
    uvicorn.run(
        "main:asgi_app",
        host="0.0.0.0",
        port=8001,
        reload=False,
    )


if __name__ == "__main__":
    run_server()
