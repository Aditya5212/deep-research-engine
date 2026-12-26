"""Tavily web search/extract/crawl/map/research MCP tools (API key required)."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from fastmcp import FastMCP
from tavily import TavilyClient

logger = logging.getLogger("mcp_server.tavily")


def _get_tavily_client() -> TavilyClient:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY environment variable is required. "
            "Please set it before using Tavily MCP tools."
        )
    return TavilyClient(api_key=api_key)


def register_tavily_tools(mcp: FastMCP) -> None:
    """Register Tavily tools and status resource onto a FastMCP server instance."""

    @mcp.tool()
    def tavily_search(
        query: str,
        search_depth: Literal["basic", "advanced", "fast", "ultra-fast"] = "basic",
        topic: Literal["general", "news", "finance"] = "general",
        max_results: int = 5,
        include_answer: Literal["false", "basic", "advanced"] = "false",
        include_raw_content: Literal["false", "markdown", "text"] = "false",
        chunks_per_source: int = 3,
        time_range: Literal["day", "week", "month", "year"] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        include_images: bool = False,
        include_image_descriptions: bool = False,
        include_favicon: bool = False,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        country: str | None = None,
        auto_parameters: bool = False,
        exact_match: bool = False,
        include_usage: bool = False,
    ) -> dict[str, Any]:
        """Execute a web search query using Tavily Search."""
        try:
            client = _get_tavily_client()
            params: dict[str, Any] = {
                "query": query,
                "search_depth": search_depth,
                "topic": topic,
                "max_results": max_results,
                "include_images": include_images,
                "include_image_descriptions": include_image_descriptions,
                "include_favicon": include_favicon,
                "auto_parameters": auto_parameters,
                "exact_match": exact_match,
                "include_usage": include_usage,
                "include_answer": False if include_answer == "false" else include_answer,
                "include_raw_content": False if include_raw_content == "false" else include_raw_content,
            }
            if search_depth == "advanced":
                params["chunks_per_source"] = max(1, min(3, chunks_per_source))
            if start_date or end_date:
                if start_date:
                    params["start_date"] = start_date
                if end_date:
                    params["end_date"] = end_date
            elif time_range:
                params["time_range"] = time_range
            if include_domains:
                params["include_domains"] = include_domains
            if exclude_domains:
                params["exclude_domains"] = exclude_domains
            if country and topic == "general":
                params["country"] = country

            logger.info("[tavily_search] query=%r depth=%s topic=%s max=%d", query, search_depth, topic, max_results)
            result = client.search(**params)
            logger.info("[tavily_search] done results=%d time=%s", len(result.get("results", [])), result.get("response_time", "?"))
            return result
        except Exception as exc:
            logger.error("[tavily_search] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "message": f"tavily_search failed: {exc}"}

    @mcp.tool()
    def tavily_extract(
        urls: list[str],
        extract_depth: Literal["basic", "advanced"] = "basic",
        output_format: Literal["markdown", "text"] = "markdown",
        include_images: bool = False,
        include_favicon: bool = False,
        query: str | None = None,
        chunks_per_source: int = 3,
        timeout: float | None = None,
        include_usage: bool = False,
    ) -> dict[str, Any]:
        """Extract web page content from one or more URLs using Tavily Extract."""
        try:
            client = _get_tavily_client()
            params: dict[str, Any] = {
                "urls": urls,
                "extract_depth": extract_depth,
                "format": output_format,
                "include_images": include_images,
                "include_favicon": include_favicon,
                "include_usage": include_usage,
            }
            if query:
                params["query"] = query
                params["chunks_per_source"] = max(1, min(5, chunks_per_source))
            if timeout is not None:
                params["timeout"] = max(1.0, min(60.0, timeout))
            logger.info("[tavily_extract] urls=%d depth=%s", len(urls), extract_depth)
            return client.extract(**params)
        except Exception as exc:
            logger.error("[tavily_extract] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "message": f"tavily_extract failed: {exc}"}

    @mcp.tool()
    def tavily_crawl(
        url: str,
        max_depth: int = 1,
        max_breadth: int = 20,
        limit: int = 50,
        instructions: str | None = None,
        chunks_per_source: int = 3,
        select_paths: list[str] | None = None,
        select_domains: list[str] | None = None,
        exclude_paths: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        allow_external: bool = True,
        include_images: bool = False,
        extract_depth: Literal["basic", "advanced"] = "basic",
        output_format: Literal["markdown", "text"] = "markdown",
        include_favicon: bool = False,
        timeout: float = 150.0,
        include_usage: bool = False,
    ) -> dict[str, Any]:
        """Crawl a website starting from a base URL using Tavily Crawl."""
        try:
            client = _get_tavily_client()
            params: dict[str, Any] = {
                "url": url,
                "max_depth": max_depth,
                "max_breadth": max_breadth,
                "limit": limit,
                "allow_external": allow_external,
                "include_images": include_images,
                "extract_depth": extract_depth,
                "format": output_format,
                "include_favicon": include_favicon,
                "timeout": max(10.0, min(150.0, timeout)),
                "include_usage": include_usage,
            }
            if instructions:
                params["instructions"] = instructions
                params["chunks_per_source"] = max(1, min(5, chunks_per_source))
            if select_paths:
                params["select_paths"] = select_paths
            if select_domains:
                params["select_domains"] = select_domains
            if exclude_paths:
                params["exclude_paths"] = exclude_paths
            if exclude_domains:
                params["exclude_domains"] = exclude_domains
            logger.info("[tavily_crawl] url=%r depth=%d limit=%d", url, max_depth, limit)
            return client.crawl(**params)
        except Exception as exc:
            logger.error("[tavily_crawl] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "message": f"tavily_crawl failed: {exc}"}

    @mcp.tool()
    def tavily_map(
        url: str,
        max_depth: int = 1,
        max_breadth: int = 20,
        limit: int = 50,
        instructions: str | None = None,
        select_paths: list[str] | None = None,
        select_domains: list[str] | None = None,
        exclude_paths: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        allow_external: bool = True,
        timeout: float = 150.0,
        include_usage: bool = False,
    ) -> dict[str, Any]:
        """Map a website's URL structure using Tavily Map."""
        try:
            client = _get_tavily_client()
            params: dict[str, Any] = {
                "url": url,
                "max_depth": max_depth,
                "max_breadth": max_breadth,
                "limit": limit,
                "allow_external": allow_external,
                "timeout": max(10.0, min(150.0, timeout)),
                "include_usage": include_usage,
            }
            if instructions:
                params["instructions"] = instructions
            if select_paths:
                params["select_paths"] = select_paths
            if select_domains:
                params["select_domains"] = select_domains
            if exclude_paths:
                params["exclude_paths"] = exclude_paths
            if exclude_domains:
                params["exclude_domains"] = exclude_domains
            logger.info("[tavily_map] url=%r depth=%d limit=%d", url, max_depth, limit)
            return client.map(**params)
        except Exception as exc:
            logger.error("[tavily_map] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "message": f"tavily_map failed: {exc}"}

    @mcp.tool()
    def tavily_research(
        input: str,
        model: Literal["mini", "pro", "auto"] = "auto",
        stream: bool = False,
        output_schema: dict | None = None,
        citation_format: Literal["numbered", "mla", "apa", "chicago"] = "numbered",
    ) -> dict[str, Any]:
        """Perform comprehensive multi-source research using Tavily Research."""
        try:
            client = _get_tavily_client()
            params: dict[str, Any] = {
                "input": input,
                "model": model,
                "stream": stream,
                "citation_format": citation_format,
            }
            if output_schema is not None:
                params["output_schema"] = output_schema
            logger.info("[tavily_research] model=%s stream=%s", model, stream)
            return client.research(**params)
        except Exception as exc:
            logger.error("[tavily_research] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "message": f"tavily_research failed: {exc}"}

    @mcp.resource("tavily://status")
    def tavily_status() -> str:
        """Check Tavily API configuration status."""
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            return "Tavily API Status: NOT CONFIGURED\nSet TAVILY_API_KEY in mcp-server/.env."
        masked = f"{api_key[:8]}...{api_key[-4:]}"
        return f"Tavily API Status: CONFIGURED\nAPI Key: {masked}\n"
