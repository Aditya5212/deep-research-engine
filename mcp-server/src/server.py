"""Pluggable FastMCP servers for read-only knowledge search + legacy unified endpoint."""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastmcp import FastMCP

from src.tools.arxiv_tools import register_arxiv_tools
from src.tools.github_tools import register_github_tools
from src.tools.hackernews_tools import register_hackernews_tools
from src.tools.osv_tools import register_osv_tools
from src.tools.packages_tools import register_package_tools
from src.tools.sec_edgar_tools import register_sec_tools
from src.tools.tavily_tools import register_tavily_tools

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Individual MCP plugin servers (true connect/disconnect per endpoint)
# ---------------------------------------------------------------------------
arxiv_mcp = FastMCP("arXiv Knowledge MCP")
register_arxiv_tools(arxiv_mcp)

github_mcp = FastMCP("GitHub Knowledge MCP")
register_github_tools(github_mcp)

sec_mcp = FastMCP("SEC EDGAR Knowledge MCP")
register_sec_tools(sec_mcp)

tavily_mcp = FastMCP("Tavily Web Search MCP")
register_tavily_tools(tavily_mcp)

packages_mcp = FastMCP("PyPI & npm Packages MCP")
register_package_tools(packages_mcp)

hn_mcp = FastMCP("Hacker News Knowledge MCP")
register_hackernews_tools(hn_mcp)

osv_mcp = FastMCP("OSV / CVE Security Advisories MCP")
register_osv_tools(osv_mcp)

# ---------------------------------------------------------------------------
# Unified legacy server (/mcp) — kept for backward compatibility
# ---------------------------------------------------------------------------
mcp = FastMCP("Deep Research Unified MCP Server")
register_arxiv_tools(mcp)
register_github_tools(mcp)
register_sec_tools(mcp)
register_package_tools(mcp)
register_hackernews_tools(mcp)
register_osv_tools(mcp)
register_tavily_tools(mcp)


def get_plugin_manifest(base_url: str = "http://localhost:8001") -> list[dict[str, Any]]:
    """Return metadata for every built-in MCP plugin hosted by this server."""
    base = base_url.rstrip("/")
    has_tavily = bool(os.getenv("TAVILY_API_KEY", "").strip())
    has_github = bool(os.getenv("GITHUB_TOKEN", "").strip())
    has_sec_ua = bool(os.getenv("SEC_USER_AGENT", "").strip())
    return [
        {
            "id": "arxiv",
            "name": "arXiv",
            "description": "Free read-only academic paper search and abstracts (no API key).",
            "url": f"{base}/arxiv/mcp",
            "free": True,
            "default_connected": True,
            "domains": ["tech", "medical", "general"],
            "tools": ["arxiv_search", "arxiv_get_paper"],
            "requires_env": [],
            "configured": True,
        },
        {
            "id": "github",
            "name": "GitHub",
            "description": "Free read-only repository and README search (optional GITHUB_TOKEN for code search/higher limits).",
            "url": f"{base}/github/mcp",
            "free": True,
            "default_connected": True,
            "domains": ["tech", "general"],
            "tools": ["github_search_repos", "github_get_readme", "github_search_code"],
            "requires_env": [],
            "configured": True,
            "enhanced_by_env": {"GITHUB_TOKEN": has_github},
        },
        {
            "id": "sec_edgar",
            "name": "SEC EDGAR",
            "description": "Free official US public company filings (10-K, 10-Q, 8-K) and XBRL financial facts.",
            "url": f"{base}/sec/mcp",
            "free": True,
            "default_connected": True,
            "domains": ["finance", "legal", "general"],
            "tools": ["sec_search_companies", "sec_get_filings", "sec_get_company_facts"],
            "requires_env": [],
            "configured": True,
            "enhanced_by_env": {"SEC_USER_AGENT": has_sec_ua},
        },
        {
            "id": "packages",
            "name": "PyPI & npm",
            "description": "Free read-only Python & JavaScript package metadata, licenses, releases, and quality scores.",
            "url": f"{base}/packages/mcp",
            "free": True,
            "default_connected": True,
            "domains": ["tech", "general"],
            "tools": ["pypi_get_package", "npm_get_package", "npm_search_packages"],
            "requires_env": [],
            "configured": True,
        },
        {
            "id": "hackernews",
            "name": "Hacker News",
            "description": "Free read-only developer discussions and community sentiment via Algolia HN API.",
            "url": f"{base}/hn/mcp",
            "free": True,
            "default_connected": True,
            "domains": ["tech", "general"],
            "tools": ["hn_search_stories", "hn_get_comments"],
            "requires_env": [],
            "configured": True,
        },
        {
            "id": "osv",
            "name": "OSV / CVE",
            "description": "Free read-only open-source vulnerability and CVE advisories via api.osv.dev.",
            "url": f"{base}/osv/mcp",
            "free": True,
            "default_connected": True,
            "domains": ["tech", "legal", "general"],
            "tools": ["osv_check_package", "osv_get_vulnerability"],
            "requires_env": [],
            "configured": True,
        },
        {
            "id": "tavily",
            "name": "Tavily",
            "description": "Paid web search/extract/crawl (uses Tavily API credits).",
            "url": f"{base}/tavily/mcp",
            "free": False,
            "default_connected": has_tavily,
            "domains": ["tech", "finance", "medical", "legal", "general"],
            "tools": ["tavily_search", "tavily_extract", "tavily_crawl", "tavily_map", "tavily_research"],
            "requires_env": ["TAVILY_API_KEY"],
            "configured": has_tavily,
        },
    ]


PLUGIN_MOUNTS: list[tuple[str, FastMCP]] = [
    ("/arxiv", arxiv_mcp),
    ("/github", github_mcp),
    ("/sec", sec_mcp),
    ("/packages", packages_mcp),
    ("/hn", hn_mcp),
    ("/osv", osv_mcp),
    ("/tavily", tavily_mcp),
]


if __name__ == "__main__":
    mcp.run()
