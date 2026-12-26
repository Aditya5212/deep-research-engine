"""Free, read-only OSV / CVE vulnerability advisory MCP tools (api.osv.dev, no key)."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from fastmcp import FastMCP

logger = logging.getLogger("mcp_server.osv")

OSV_QUERY_URL = "https://api.osv.dev/v1/query"
OSV_VULN_URL = "https://api.osv.dev/v1/vulns/{vuln_id}"


def _summarize_vuln(v: dict[str, Any]) -> dict[str, Any]:
    fixed_versions: list[str] = []
    for affected in v.get("affected") or []:
        for r in affected.get("ranges") or []:
            for ev in r.get("events") or []:
                if ev.get("fixed"):
                    fixed_versions.append(str(ev["fixed"]))
    refs = [r.get("url") for r in (v.get("references") or []) if r.get("url")]
    severity = [s.get("score") for s in (v.get("severity") or []) if s.get("score")]
    vid = v.get("id", "")
    return {
        "id": vid,
        "aliases": v.get("aliases") or [],
        "summary": v.get("summary") or (v.get("details") or "")[:240],
        "published": v.get("published"),
        "modified": v.get("modified"),
        "severity": severity,
        "fixed_versions": sorted(set(fixed_versions))[:10],
        "references": refs[:5],
        "url": f"https://osv.dev/vulnerability/{vid}" if vid else "",
    }


def register_osv_tools(mcp: FastMCP) -> None:
    """Register strictly read-only OSV/CVE security advisory tools onto a FastMCP server."""

    @mcp.tool()
    def osv_check_package(
        ecosystem: str,
        package_name: str,
        version: str | None = None,
        max_results: int = 8,
    ) -> dict[str, Any]:
        """Check a package for known security advisories / CVEs via OSV.dev (free, read-only).

        Args:
            ecosystem: OSV ecosystem name (e.g. 'PyPI', 'npm', 'Go', 'crates.io', 'Maven').
            package_name: Exact package name (e.g. 'fastapi', 'lodash', 'urllib3').
            version: Optional version string (e.g. '0.100.0'); omit to list known advisories.
            max_results: Maximum vulnerabilities to return (1-25).
        """
        try:
            capped = max(1, min(25, max_results))
            payload: dict[str, Any] = {
                "package": {"name": package_name.strip(), "ecosystem": ecosystem.strip()}
            }
            if version and version.strip():
                payload["version"] = version.strip()
            logger.info("[osv_check_package] %s/%s@%s", ecosystem, package_name, version or "any")
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(OSV_QUERY_URL, json=payload)
                resp.raise_for_status()
            vulns = resp.json().get("vulns") or []
            summaries = [_summarize_vuln(v) for v in vulns[:capped]]
            return {
                "ecosystem": ecosystem,
                "package": package_name,
                "version": version,
                "total_found": len(vulns),
                "returned": len(summaries),
                "vulnerabilities": summaries,
            }
        except Exception as exc:
            logger.error("[osv_check_package] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "vulnerabilities": []}

    @mcp.tool()
    def osv_get_vulnerability(vuln_id: str) -> dict[str, Any]:
        """Fetch full details and references for an OSV/GHSA/CVE advisory ID (free, read-only).

        Args:
            vuln_id: Advisory identifier (e.g. 'GHSA-...', 'PYSEC-...', 'CVE-...').
        """
        clean_id = vuln_id.strip()
        try:
            logger.info("[osv_get_vulnerability] %s", clean_id)
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(OSV_VULN_URL.format(vuln_id=clean_id))
                resp.raise_for_status()
            data = resp.json()
            summary = _summarize_vuln(data)
            summary["details"] = (data.get("details") or "")[:2000]
            return {"vulnerability": summary}
        except Exception as exc:
            logger.error("[osv_get_vulnerability] failed for %s: %s: %s", clean_id, type(exc).__name__, exc)
            return {"error": str(exc), "vulnerability": None}
