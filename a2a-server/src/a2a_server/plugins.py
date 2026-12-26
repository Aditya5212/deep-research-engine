"""Dynamic per-plugin MCP connection manager owned exclusively by A2A sub-agents.

Each plugin maintains its own FastMCP/MCPAdapter session so connecting or
disconnecting a plugin opens or closes its live MCP transport immediately.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse

import httpx
from langchain.mcp import MCPAdapter
from pydantic import BaseModel, Field

from a2a_server.app_logger import get_logger
from a2a_server.config import settings

logger = get_logger("a2a.plugins")

VALID_DOMAINS = ("tech", "finance", "medical", "legal", "general")


class PluginInfo(BaseModel):
    id: str
    name: str
    description: str = ""
    url: str
    free: bool = True
    domains: list[str] = Field(default_factory=lambda: ["general"])
    tools: list[str] = Field(default_factory=list)
    connected: bool = False
    configured: bool = True
    custom: bool = False
    default_connected: bool = True
    error: str | None = None


def _default_plugins(base_url: str) -> list[PluginInfo]:
    base = base_url.rstrip("/")
    return [
        PluginInfo(
            id="arxiv",
            name="arXiv",
            description="Free read-only academic paper search and abstracts (no API key).",
            url=f"{base}/arxiv/mcp",
            free=True,
            domains=["tech", "medical", "general"],
            default_connected=True,
        ),
        PluginInfo(
            id="github",
            name="GitHub",
            description="Free read-only repository and README search (optional GITHUB_TOKEN).",
            url=f"{base}/github/mcp",
            free=True,
            domains=["tech", "general"],
            default_connected=True,
        ),
        PluginInfo(
            id="sec_edgar",
            name="SEC EDGAR",
            description="Free official US public company filings and XBRL financial facts.",
            url=f"{base}/sec/mcp",
            free=True,
            domains=["finance", "legal", "general"],
            default_connected=True,
        ),
        PluginInfo(
            id="packages",
            name="PyPI & npm",
            description="Free read-only PyPI and npm package metadata, licenses, and release stats.",
            url=f"{base}/packages/mcp",
            free=True,
            domains=["tech", "general"],
            default_connected=True,
        ),
        PluginInfo(
            id="hackernews",
            name="Hacker News",
            description="Free read-only developer discussions and sentiment via Algolia HN API.",
            url=f"{base}/hn/mcp",
            free=True,
            domains=["tech", "general"],
            default_connected=True,
        ),
        PluginInfo(
            id="osv",
            name="OSV / CVE",
            description="Free read-only security advisories and CVEs via api.osv.dev.",
            url=f"{base}/osv/mcp",
            free=True,
            domains=["tech", "legal", "general"],
            default_connected=True,
        ),
        PluginInfo(
            id="tavily",
            name="Tavily",
            description="Paid web search/extract/crawl (uses Tavily API credits).",
            url=f"{base}/tavily/mcp",
            free=False,
            domains=list(VALID_DOMAINS),
            default_connected=False,
        ),
    ]


def _validate_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Custom MCP plugin URL must be a valid http:// or https:// URL")
    return url.strip()


class MCPPluginManager:
    """Lifecycle-managed registry of pluggable read-only MCP servers."""

    def __init__(self, plugin_server_url: str | None = None) -> None:
        self.plugin_server_url = (
            plugin_server_url or settings.mcp_plugin_server_url
        ).rstrip("/")
        self._plugins: dict[str, PluginInfo] = {}
        self._adapters: dict[str, MCPAdapter] = {}
        self._tools: dict[str, list[Any]] = {}
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Discover built-in plugins and connect default-enabled free ones."""
        async with self._lock:
            if self._initialized:
                return
            discovered = await self._discover_builtin()
            for info in discovered:
                self._plugins[info.id] = info
            self._initialized = True

        # Connect default-enabled plugins outside lock (or via connect()).
        for info in list(self._plugins.values()):
            if info.default_connected and info.configured:
                try:
                    await self.connect(info.id)
                except Exception as exc:
                    logger.warning("[PLUGINS] Auto-connect skipped for %s: %s", info.id, exc)

    async def _discover_builtin(self) -> list[PluginInfo]:
        manifest_url = f"{self.plugin_server_url}/plugins"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(manifest_url)
                resp.raise_for_status()
            raw = resp.json().get("plugins", [])
            if raw:
                return [
                    PluginInfo(
                        id=p["id"],
                        name=p.get("name", p["id"]),
                        description=p.get("description", ""),
                        url=p["url"],
                        free=bool(p.get("free", True)),
                        domains=list(p.get("domains", ["general"])),
                        tools=list(p.get("tools", [])),
                        configured=bool(p.get("configured", True)),
                        default_connected=bool(p.get("default_connected", True)),
                    )
                    for p in raw
                ]
        except Exception as exc:
            logger.warning(
                "[PLUGINS] Could not fetch manifest from %s (%s) — using defaults",
                manifest_url,
                exc,
            )
        return _default_plugins(self.plugin_server_url)

    async def list_plugins(self) -> list[dict[str, Any]]:
        if not self._initialized:
            await self.initialize()
        return [info.model_dump() for info in self._plugins.values()]

    async def connect(self, plugin_id: str) -> dict[str, Any]:
        """Connect a plugin's live MCPAdapter session and discover its tools."""
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            info = self._plugins.get(plugin_id)
            if info is None:
                raise KeyError(f"Unknown MCP plugin '{plugin_id}'")
            if plugin_id in self._adapters:
                return info.model_dump()

            adapter = MCPAdapter(info.url)
            try:
                await adapter.__aenter__()
                tools = await adapter.list_tools()
                # Exclude high-level tavily_research from the sub-agent loop.
                tools = [t for t in tools if getattr(t, "name", "") != "tavily_research"]
            except Exception as exc:
                try:
                    await adapter.__aexit__(None, None, None)
                except Exception:
                    pass
                info.connected = False
                info.error = f"{type(exc).__name__}: {exc}"
                logger.error("[PLUGINS] Failed to connect %s (%s): %s", plugin_id, info.url, exc)
                raise RuntimeError(f"Failed to connect plugin '{plugin_id}': {exc}") from exc

            self._adapters[plugin_id] = adapter
            self._tools[plugin_id] = tools
            info.connected = True
            info.error = None
            info.tools = [getattr(t, "name", "") for t in tools]
            logger.info(
                "[PLUGINS] Connected %s (%s) | tools=%s",
                plugin_id,
                info.url,
                info.tools,
            )
            return info.model_dump()

    async def disconnect(self, plugin_id: str) -> dict[str, Any]:
        """Close a plugin's live MCPAdapter session and remove its tools."""
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            info = self._plugins.get(plugin_id)
            if info is None:
                raise KeyError(f"Unknown MCP plugin '{plugin_id}'")
            adapter = self._adapters.pop(plugin_id, None)
            self._tools.pop(plugin_id, None)
            if adapter is not None:
                try:
                    await adapter.__aexit__(None, None, None)
                except Exception as exc:
                    logger.warning("[PLUGINS] Error closing %s: %s", plugin_id, exc)
            info.connected = False
            info.error = None
            logger.info("[PLUGINS] Disconnected %s", plugin_id)
            return info.model_dump()

    async def register_custom(
        self,
        *,
        plugin_id: str,
        name: str,
        url: str,
        description: str = "",
        domains: list[str] | None = None,
        auto_connect: bool = True,
    ) -> dict[str, Any]:
        """Register (and optionally connect) a custom external Streamable HTTP MCP plugin."""
        if not self._initialized:
            await self.initialize()
        clean_id = plugin_id.strip().lower().replace(" ", "_")
        if not clean_id or not clean_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("plugin_id must contain only letters, numbers, '-' or '_'")
        clean_url = _validate_http_url(url)
        valid_domains = [d for d in (domains or ["general"]) if d in VALID_DOMAINS] or ["general"]

        async with self._lock:
            if clean_id in self._plugins:
                raise ValueError(f"Plugin '{clean_id}' already exists")
            info = PluginInfo(
                id=clean_id,
                name=name.strip() or clean_id,
                description=description.strip(),
                url=clean_url,
                free=True,
                domains=valid_domains,
                custom=True,
                default_connected=False,
            )
            self._plugins[clean_id] = info

        if auto_connect:
            try:
                return await self.connect(clean_id)
            except Exception:
                # Keep registered with error status so user can fix/disconnect/remove.
                return info.model_dump()
        return info.model_dump()

    async def remove_custom(self, plugin_id: str) -> dict[str, Any]:
        """Disconnect and remove a custom-registered MCP plugin."""
        if not self._initialized:
            await self.initialize()
        info = self._plugins.get(plugin_id)
        if info is None:
            raise KeyError(f"Unknown MCP plugin '{plugin_id}'")
        if not info.custom:
            raise ValueError(f"Built-in plugin '{plugin_id}' cannot be deleted — disconnect it instead")
        await self.disconnect(plugin_id)
        async with self._lock:
            self._plugins.pop(plugin_id, None)
        return {"removed": plugin_id}

    async def get_tools(
        self,
        *,
        domain: str = "general",
        include_tavily: bool = True,
    ) -> list[Any]:
        """Collect LangChain tools from all currently connected plugins matching a domain."""
        if not self._initialized:
            await self.initialize()
        selected: list[Any] = []
        seen_names: set[str] = set()
        for plugin_id, tools in list(self._tools.items()):
            info = self._plugins.get(plugin_id)
            if not info or not info.connected:
                continue
            if not include_tavily and plugin_id == "tavily":
                continue
            if domain != "general" and domain not in info.domains:
                continue
            for tool in tools:
                tname = getattr(tool, "name", "")
                if tname and tname not in seen_names:
                    seen_names.add(tname)
                    selected.append(tool)
        return selected

    async def close_all(self) -> None:
        """Disconnect every active plugin session cleanly on shutdown."""
        async with self._lock:
            for plugin_id, adapter in list(self._adapters.items()):
                try:
                    await adapter.__aexit__(None, None, None)
                except Exception as exc:
                    logger.warning("[PLUGINS] Error closing %s: %s", plugin_id, exc)
                if plugin_id in self._plugins:
                    self._plugins[plugin_id].connected = False
            self._adapters.clear()
            self._tools.clear()


plugin_manager = MCPPluginManager()
