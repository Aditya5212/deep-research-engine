"""Free, read-only GitHub knowledge search MCP tools (optional GITHUB_TOKEN)."""

from __future__ import annotations

import base64
import logging
import os
from typing import Any, Literal

import httpx
from fastmcp import FastMCP

logger = logging.getLogger("mcp_server.github")

GITHUB_API_URL = "https://api.github.com"


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "DeepResearchEngine/1.0 (read-only knowledge search)",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def register_github_tools(mcp: FastMCP) -> None:
    """Register strictly read-only GitHub search/README tools onto a FastMCP instance."""

    @mcp.tool()
    def github_search_repos(
        query: str,
        language: str | None = None,
        sort: Literal["stars", "forks", "updated"] = "stars",
        max_results: int = 5,
    ) -> dict[str, Any]:
        """Search public GitHub repositories for technical references (read-only).

        Args:
            query: Keywords (e.g. 'model context protocol python').
            language: Optional language filter (e.g. 'python', 'typescript').
            sort: Sort order ('stars', 'forks', 'updated').
            max_results: Max repositories to return (1-20).
        """
        try:
            capped = max(1, min(20, max_results))
            q = f"{query} language:{language.strip()}" if language else query
            logger.info("[github_search_repos] q=%r sort=%s max=%d", q, sort, capped)
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(
                    f"{GITHUB_API_URL}/search/repositories",
                    params={"q": q, "sort": sort, "order": "desc", "per_page": capped},
                    headers=_headers(),
                )
                resp.raise_for_status()
            items = resp.json().get("items", [])
            results = [
                {
                    "full_name": r.get("full_name"),
                    "description": r.get("description"),
                    "url": r.get("html_url"),
                    "stars": r.get("stargazers_count"),
                    "forks": r.get("forks_count"),
                    "language": r.get("language"),
                    "topics": r.get("topics", []),
                    "updated_at": r.get("updated_at"),
                }
                for r in items
            ]
            return {"query": q, "count": len(results), "results": results}
        except Exception as exc:
            logger.error("[github_search_repos] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "results": []}

    @mcp.tool()
    def github_get_readme(
        owner: str,
        repo: str,
        max_chars: int = 8000,
    ) -> dict[str, Any]:
        """Read the README markdown of a public GitHub repository (read-only).

        Args:
            owner: Repository owner/org (e.g. 'modelcontextprotocol').
            repo: Repository name (e.g. 'servers').
            max_chars: Maximum characters to return (500-20000).
        """
        try:
            capped = max(500, min(20000, max_chars))
            logger.info("[github_get_readme] %s/%s", owner, repo)
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(
                    f"{GITHUB_API_URL}/repos/{owner.strip()}/{repo.strip()}/readme",
                    headers=_headers(),
                )
                resp.raise_for_status()
            data = resp.json()
            encoded = data.get("content", "")
            text = base64.b64decode(encoded).decode("utf-8", errors="replace") if encoded else ""
            return {
                "repo": f"{owner}/{repo}",
                "url": data.get("html_url"),
                "truncated": len(text) > capped,
                "content": text[:capped],
            }
        except Exception as exc:
            logger.error("[github_get_readme] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "content": ""}

    @mcp.tool()
    def github_search_code(
        query: str,
        repo: str | None = None,
        max_results: int = 5,
    ) -> dict[str, Any]:
        """Search public code snippets on GitHub (read-only; requires GITHUB_TOKEN).

        Args:
            query: Code search keywords.
            repo: Optional 'owner/repo' filter.
            max_results: Max matches to return (1-20).
        """
        if not os.getenv("GITHUB_TOKEN", "").strip():
            return {
                "error": "GITHUB_TOKEN is not configured. GitHub code search requires a token; use github_search_repos or github_get_readme for unauthenticated searches.",
                "results": [],
            }
        try:
            capped = max(1, min(20, max_results))
            q = f"{query} repo:{repo.strip()}" if repo else query
            logger.info("[github_search_code] q=%r max=%d", q, capped)
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(
                    f"{GITHUB_API_URL}/search/code",
                    params={"q": q, "per_page": capped},
                    headers=_headers(),
                )
                resp.raise_for_status()
            items = resp.json().get("items", [])
            results = [
                {
                    "name": item.get("name"),
                    "path": item.get("path"),
                    "repo": (item.get("repository") or {}).get("full_name"),
                    "url": item.get("html_url"),
                }
                for item in items
            ]
            return {"query": q, "count": len(results), "results": results}
        except Exception as exc:
            logger.error("[github_search_code] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "results": []}
