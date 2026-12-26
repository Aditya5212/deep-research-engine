"""Free, read-only arXiv knowledge search MCP tools (no API key required)."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import Any, Literal

import httpx
from fastmcp import FastMCP

logger = logging.getLogger("mcp_server.arxiv")

ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _clean_text(text: str | None) -> str:
    return " ".join((text or "").split())


def _parse_entry(entry: ET.Element) -> dict[str, Any]:
    raw_id = _clean_text(entry.findtext("atom:id", default="", namespaces=_ATOM_NS))
    arxiv_id = raw_id.rsplit("/", 1)[-1] if "/" in raw_id else raw_id
    authors = [
        _clean_text(a.findtext("atom:name", default="", namespaces=_ATOM_NS))
        for a in entry.findall("atom:author", namespaces=_ATOM_NS)
    ]
    categories = [
        c.attrib.get("term", "")
        for c in entry.findall("atom:category", namespaces=_ATOM_NS)
        if c.attrib.get("term")
    ]
    pdf_url = ""
    for link in entry.findall("atom:link", namespaces=_ATOM_NS):
        if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
            pdf_url = link.attrib.get("href", "")
            break
    if not pdf_url and arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

    return {
        "arxiv_id": arxiv_id,
        "title": _clean_text(entry.findtext("atom:title", default="", namespaces=_ATOM_NS)),
        "summary": _clean_text(entry.findtext("atom:summary", default="", namespaces=_ATOM_NS)),
        "authors": [a for a in authors if a],
        "categories": categories,
        "published": _clean_text(entry.findtext("atom:published", default="", namespaces=_ATOM_NS)),
        "updated": _clean_text(entry.findtext("atom:updated", default="", namespaces=_ATOM_NS)),
        "abstract_url": raw_id,
        "pdf_url": pdf_url,
    }


def _fetch_arxiv(params: dict[str, Any]) -> list[dict[str, Any]]:
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        resp = client.get(
            ARXIV_API_URL,
            params=params,
            headers={"User-Agent": "DeepResearchEngine/1.0 (read-only knowledge search)"},
        )
        resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return [_parse_entry(e) for e in root.findall("atom:entry", namespaces=_ATOM_NS)]


def register_arxiv_tools(mcp: FastMCP) -> None:
    """Register read-only arXiv tools onto a FastMCP server instance."""

    @mcp.tool()
    def arxiv_search(
        query: str,
        max_results: int = 5,
        category: str | None = None,
        sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = "relevance",
    ) -> dict[str, Any]:
        """Search arXiv research papers (free, read-only, no API key required).

        Args:
            query: Search keywords or phrase (e.g. 'Model Context Protocol' or 'RAG evaluation').
            max_results: Number of papers to return (1-20).
            category: Optional arXiv category filter (e.g. 'cs.AI', 'cs.LG', 'q-bio').
            sort_by: Sort order ('relevance', 'lastUpdatedDate', 'submittedDate').
        """
        try:
            capped = max(1, min(20, max_results))
            search_query = f"all:{query}"
            if category:
                search_query = f"cat:{category.strip()} AND ({search_query})"
            logger.info("[arxiv_search] q=%r max=%d cat=%s", query, capped, category)
            papers = _fetch_arxiv(
                {
                    "search_query": search_query,
                    "start": 0,
                    "max_results": capped,
                    "sortBy": sort_by,
                    "sortOrder": "descending",
                }
            )
            return {"query": query, "count": len(papers), "results": papers}
        except Exception as exc:
            logger.error("[arxiv_search] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "results": []}

    @mcp.tool()
    def arxiv_get_paper(arxiv_id: str) -> dict[str, Any]:
        """Retrieve metadata and full abstract for a specific arXiv paper ID (read-only).

        Args:
            arxiv_id: Paper identifier (e.g. '2401.12345' or '1706.03762').
        """
        try:
            clean_id = arxiv_id.strip().removeprefix("arxiv:").removeprefix("arXiv:")
            logger.info("[arxiv_get_paper] id=%s", clean_id)
            papers = _fetch_arxiv({"id_list": clean_id})
            if not papers:
                return {"error": f"No paper found for arXiv ID '{clean_id}'", "paper": None}
            return {"paper": papers[0]}
        except Exception as exc:
            logger.error("[arxiv_get_paper] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "paper": None}
