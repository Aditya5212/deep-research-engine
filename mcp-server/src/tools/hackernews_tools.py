"""Free, read-only Hacker News search MCP tools via Algolia HN API (no key required)."""

from __future__ import annotations

import html
import logging
import re
from typing import Any, Literal

import httpx
from fastmcp import FastMCP

logger = logging.getLogger("mcp_server.hackernews")

HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search"
HN_SEARCH_DATE_URL = "https://hn.algolia.com/api/v1/search_by_date"
HN_ITEM_URL = "https://hn.algolia.com/api/v1/items/{item_id}"
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str | None, max_chars: int = 500) -> str:
    cleaned = html.unescape(_TAG_RE.sub(" ", text or ""))
    cleaned = " ".join(cleaned.split())
    return (cleaned[:max_chars] + "...") if len(cleaned) > max_chars else cleaned


def register_hackernews_tools(mcp: FastMCP) -> None:
    """Register strictly read-only Hacker News discussion tools onto a FastMCP server."""

    @mcp.tool()
    def hn_search_stories(
        query: str,
        max_results: int = 5,
        sort_by: Literal["relevance", "date"] = "relevance",
    ) -> dict[str, Any]:
        """Search Hacker News stories for developer sentiment and technical discussions (free, read-only).

        Args:
            query: Search keywords (e.g. 'Model Context Protocol' or 'FastMCP').
            max_results: Maximum stories to return (1-20).
            sort_by: Sort order ('relevance' or 'date').
        """
        try:
            capped = max(1, min(20, max_results))
            endpoint = HN_SEARCH_DATE_URL if sort_by == "date" else HN_SEARCH_URL
            logger.info("[hn_search_stories] q=%r sort=%s max=%d", query, sort_by, capped)
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(
                    endpoint,
                    params={"query": query, "tags": "story", "hitsPerPage": capped},
                )
                resp.raise_for_status()
            hits = resp.json().get("hits") or []
            results = [
                {
                    "story_id": h.get("objectID"),
                    "title": h.get("title"),
                    "url": h.get("url")
                    or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                    "hn_url": f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                    "points": h.get("points", 0),
                    "num_comments": h.get("num_comments", 0),
                    "author": h.get("author"),
                    "created_at": h.get("created_at"),
                }
                for h in hits
            ]
            return {"query": query, "count": len(results), "results": results}
        except Exception as exc:
            logger.error("[hn_search_stories] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "results": []}

    @mcp.tool()
    def hn_get_comments(story_id: str, max_comments: int = 8) -> dict[str, Any]:
        """Fetch top-level community comments for a Hacker News story (free, read-only).

        Args:
            story_id: Hacker News item/story ID from hn_search_stories.
            max_comments: Maximum comments to return (1-20).
        """
        clean_id = story_id.strip()
        try:
            capped = max(1, min(20, max_comments))
            logger.info("[hn_get_comments] story_id=%s max=%d", clean_id, capped)
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(HN_ITEM_URL.format(item_id=clean_id))
                resp.raise_for_status()
            data = resp.json()
            children = data.get("children") or []
            comments = []
            for child in children:
                text = _strip_html(child.get("text"), max_chars=500)
                if not text:
                    continue
                comments.append(
                    {
                        "author": child.get("author"),
                        "created_at": child.get("created_at"),
                        "text": text,
                    }
                )
                if len(comments) >= capped:
                    break
            return {
                "story_id": clean_id,
                "title": data.get("title"),
                "hn_url": f"https://news.ycombinator.com/item?id={clean_id}",
                "count": len(comments),
                "comments": comments,
            }
        except Exception as exc:
            logger.error("[hn_get_comments] failed for %s: %s: %s", clean_id, type(exc).__name__, exc)
            return {"error": str(exc), "comments": []}
