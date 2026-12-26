"""Free, read-only PyPI and npm package metadata MCP tools (no API key required)."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from fastmcp import FastMCP

logger = logging.getLogger("mcp_server.packages")

PYPI_URL = "https://pypi.org/pypi/{name}/json"
NPM_PKG_URL = "https://registry.npmjs.org/{name}"
NPM_SEARCH_URL = "https://registry.npmjs.org/-/v1/search"
_HEADERS = {"User-Agent": "DeepResearchEngine/1.0 (read-only technical due diligence)"}


def register_package_tools(mcp: FastMCP) -> None:
    """Register strictly read-only PyPI & npm registry tools onto a FastMCP server."""

    @mcp.tool()
    def pypi_get_package(package_name: str) -> dict[str, Any]:
        """Fetch package metadata, license, release date, and links from PyPI (free, read-only).

        Args:
            package_name: Exact PyPI distribution name (e.g. 'fastapi', 'langgraph').
        """
        clean = package_name.strip()
        try:
            logger.info("[pypi_get_package] %s", clean)
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                resp = client.get(PYPI_URL.format(name=clean), headers=_HEADERS)
                resp.raise_for_status()
            data = resp.json()
            info = data.get("info") or {}
            releases = data.get("releases") or {}
            version = info.get("version", "")
            latest_files = releases.get(version) or []
            latest_upload = max(
                (f.get("upload_time_iso_8601", "") for f in latest_files),
                default="",
            )
            project_urls = info.get("project_urls") or {}
            requires_dist = info.get("requires_dist") or []
            return {
                "ecosystem": "PyPI",
                "name": info.get("name", clean),
                "version": version,
                "summary": info.get("summary"),
                "license": info.get("license_expression") or info.get("license"),
                "requires_python": info.get("requires_python"),
                "author": info.get("author") or info.get("author_email"),
                "latest_release_at": latest_upload,
                "release_count": len(releases),
                "dependencies_count": len(requires_dist),
                "home_page": info.get("home_page") or project_urls.get("Homepage"),
                "project_urls": project_urls,
                "url": f"https://pypi.org/project/{info.get('name', clean)}/",
            }
        except Exception as exc:
            logger.error("[pypi_get_package] failed for %s: %s: %s", clean, type(exc).__name__, exc)
            return {"error": str(exc), "package": clean}

    @mcp.tool()
    def npm_get_package(package_name: str) -> dict[str, Any]:
        """Fetch package metadata, license, release date, and links from npm (free, read-only).

        Args:
            package_name: Exact npm package name (e.g. 'next', '@modelcontextprotocol/sdk').
        """
        clean = package_name.strip()
        try:
            logger.info("[npm_get_package] %s", clean)
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                resp = client.get(NPM_PKG_URL.format(name=clean), headers=_HEADERS)
                resp.raise_for_status()
            data = resp.json()
            dist_tags = data.get("dist-tags") or {}
            latest = dist_tags.get("latest", "")
            latest_meta = (data.get("versions") or {}).get(latest) or {}
            time_map = data.get("time") or {}
            repo = data.get("repository") or {}
            repo_url = repo.get("url", "") if isinstance(repo, dict) else str(repo)
            repo_url = repo_url.removeprefix("git+").removesuffix(".git")
            return {
                "ecosystem": "npm",
                "name": data.get("name", clean),
                "version": latest,
                "description": data.get("description"),
                "license": data.get("license"),
                "latest_release_at": time_map.get(latest, ""),
                "created_at": time_map.get("created", ""),
                "maintainers_count": len(data.get("maintainers") or []),
                "dependencies_count": len(latest_meta.get("dependencies") or {}),
                "homepage": data.get("homepage"),
                "repository_url": repo_url,
                "url": f"https://www.npmjs.com/package/{data.get('name', clean)}",
            }
        except Exception as exc:
            logger.error("[npm_get_package] failed for %s: %s: %s", clean, type(exc).__name__, exc)
            return {"error": str(exc), "package": clean}

    @mcp.tool()
    def npm_search_packages(query: str, max_results: int = 5) -> dict[str, Any]:
        """Search public npm packages with quality/maintenance scores (free, read-only).

        Args:
            query: Search keywords (e.g. 'model context protocol').
            max_results: Maximum packages to return (1-20).
        """
        try:
            capped = max(1, min(20, max_results))
            logger.info("[npm_search_packages] q=%r max=%d", query, capped)
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                resp = client.get(
                    NPM_SEARCH_URL,
                    params={"text": query, "size": capped},
                    headers=_HEADERS,
                )
                resp.raise_for_status()
            objects = resp.json().get("objects") or []
            results = []
            for obj in objects:
                pkg = obj.get("package") or {}
                score = (obj.get("score") or {}).get("detail") or {}
                results.append(
                    {
                        "name": pkg.get("name"),
                        "version": pkg.get("version"),
                        "description": pkg.get("description"),
                        "date": pkg.get("date"),
                        "url": (pkg.get("links") or {}).get("npm")
                        or f"https://www.npmjs.com/package/{pkg.get('name')}",
                        "repository": (pkg.get("links") or {}).get("repository"),
                        "quality_score": round(score.get("quality", 0.0), 3),
                        "maintenance_score": round(score.get("maintenance", 0.0), 3),
                        "popularity_score": round(score.get("popularity", 0.0), 3),
                    }
                )
            return {"query": query, "count": len(results), "results": results}
        except Exception as exc:
            logger.error("[npm_search_packages] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "results": []}
