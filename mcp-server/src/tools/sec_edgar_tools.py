"""Free, read-only SEC EDGAR filings & XBRL facts MCP tools (official data.sec.gov)."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from fastmcp import FastMCP

logger = logging.getLogger("mcp_server.sec_edgar")

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{concept}.json"

# In-memory cache of SEC ticker/CIK directory.
_tickers_cache: list[dict[str, Any]] | None = None


def _headers() -> dict[str, str]:
    ua = os.getenv(
        "SEC_USER_AGENT",
        "DeepResearchEngine/1.0 (research-tool@example.com)",
    ).strip()
    return {"User-Agent": ua, "Accept": "application/json"}


def _load_tickers() -> list[dict[str, Any]]:
    global _tickers_cache
    if _tickers_cache is not None:
        return _tickers_cache
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        resp = client.get(TICKERS_URL, headers=_headers())
        resp.raise_for_status()
    raw = resp.json()
    _tickers_cache = [
        {
            "cik": str(v.get("cik_str", "")).zfill(10),
            "ticker": str(v.get("ticker", "")).upper(),
            "title": str(v.get("title", "")),
        }
        for v in raw.values()
    ]
    return _tickers_cache


def _resolve_cik(cik_or_ticker: str) -> tuple[str, str]:
    cleaned = cik_or_ticker.strip()
    if cleaned.isdigit():
        return cleaned.zfill(10), cleaned
    upper = cleaned.upper()
    companies = _load_tickers()
    for c in companies:
        if c["ticker"] == upper:
            return c["cik"], c["title"]
    for c in companies:
        if upper in c["title"].upper():
            return c["cik"], c["title"]
    raise ValueError(f"Could not resolve SEC company for '{cik_or_ticker}'")


def register_sec_tools(mcp: FastMCP) -> None:
    """Register strictly read-only SEC EDGAR knowledge tools onto a FastMCP instance."""

    @mcp.tool()
    def sec_search_companies(query: str, max_results: int = 5) -> dict[str, Any]:
        """Search US public companies by ticker or name via SEC EDGAR (free, read-only).

        Args:
            query: Ticker symbol (e.g. 'AAPL') or company name fragment (e.g. 'NVIDIA').
            max_results: Max matches to return (1-20).
        """
        try:
            capped = max(1, min(20, max_results))
            q = query.strip().upper()
            logger.info("[sec_search_companies] q=%r", query)
            companies = _load_tickers()
            exact = [c for c in companies if c["ticker"] == q]
            partial = [c for c in companies if c["ticker"] != q and (q in c["ticker"] or q in c["title"].upper())]
            matches = (exact + partial)[:capped]
            return {"query": query, "count": len(matches), "results": matches}
        except Exception as exc:
            logger.error("[sec_search_companies] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "results": []}

    @mcp.tool()
    def sec_get_filings(
        cik_or_ticker: str,
        form_types: list[str] | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Retrieve recent SEC EDGAR filings (10-K, 10-Q, 8-K, etc.) for a company (read-only).

        Args:
            cik_or_ticker: Company ticker (e.g. 'MSFT') or 10-digit CIK.
            form_types: Optional filter list (e.g. ['10-K', '10-Q', '8-K']).
            limit: Max filings to return (1-25).
        """
        try:
            capped = max(1, min(25, limit))
            cik, name = _resolve_cik(cik_or_ticker)
            logger.info("[sec_get_filings] %s (%s) forms=%s", name, cik, form_types)
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(SUBMISSIONS_URL.format(cik=cik), headers=_headers())
                resp.raise_for_status()
            data = resp.json()
            recent = (data.get("filings") or {}).get("recent") or {}
            forms = recent.get("form", [])
            dates = recent.get("filingDate", [])
            accessions = recent.get("accessionNumber", [])
            docs = recent.get("primaryDocument", [])
            descs = recent.get("primaryDocDescription", [])
            wanted = {f.upper().strip() for f in form_types} if form_types else None

            results = []
            cik_int = str(int(cik))
            for i, form in enumerate(forms):
                if wanted and form.upper() not in wanted:
                    continue
                acc = accessions[i] if i < len(accessions) else ""
                acc_nodash = acc.replace("-", "")
                doc = docs[i] if i < len(docs) else ""
                url = (
                    f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}"
                    if acc_nodash and doc
                    else ""
                )
                results.append(
                    {
                        "form": form,
                        "filing_date": dates[i] if i < len(dates) else "",
                        "accession_number": acc,
                        "description": descs[i] if i < len(descs) else "",
                        "url": url,
                    }
                )
                if len(results) >= capped:
                    break
            return {"company": data.get("name", name), "cik": cik, "count": len(results), "filings": results}
        except Exception as exc:
            logger.error("[sec_get_filings] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "filings": []}

    @mcp.tool()
    def sec_get_company_facts(
        cik_or_ticker: str,
        concept: str = "Revenues",
        limit: int = 6,
    ) -> dict[str, Any]:
        """Fetch recent US-GAAP XBRL reported facts from SEC EDGAR (read-only).

        Args:
            cik_or_ticker: Company ticker (e.g. 'AAPL') or CIK.
            concept: US-GAAP XBRL tag (e.g. 'Revenues', 'NetIncomeLoss', 'Assets', 'EarningsPerShareBasic').
            limit: Max most recent entries to return (1-20).
        """
        try:
            capped = max(1, min(20, limit))
            cik, name = _resolve_cik(cik_or_ticker)
            logger.info("[sec_get_company_facts] %s (%s) concept=%s", name, cik, concept)
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(CONCEPT_URL.format(cik=cik, concept=concept.strip()), headers=_headers())
                resp.raise_for_status()
            data = resp.json()
            units = data.get("units") or {}
            # Prefer USD when present, otherwise take the first reported unit.
            unit_key = "USD" if "USD" in units else next(iter(units.keys()), "")
            entries = units.get(unit_key, []) if unit_key else []
            entries_sorted = sorted(entries, key=lambda x: x.get("end", ""), reverse=True)[:capped]
            facts = [
                {
                    "end": e.get("end"),
                    "val": e.get("val"),
                    "unit": unit_key,
                    "fy": e.get("fy"),
                    "fp": e.get("fp"),
                    "form": e.get("form"),
                    "filed": e.get("filed"),
                }
                for e in entries_sorted
            ]
            return {
                "company": data.get("entityName", name),
                "cik": cik,
                "concept": concept,
                "label": data.get("label", concept),
                "facts": facts,
            }
        except Exception as exc:
            logger.error("[sec_get_company_facts] failed: %s: %s", type(exc).__name__, exc)
            return {"error": str(exc), "facts": []}
