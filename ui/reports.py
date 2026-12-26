"""Report parsing, source-card extraction, and Markdown export helpers for the UI."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_RAW_URL_RE = re.compile(r"(?<![(\[])(?P<url>https?://[^\s)>\]\"']+)")

_SOURCE_BADGES: tuple[tuple[str, str], ...] = (
    ("arxiv.org", "arXiv"),
    ("github.com", "GitHub"),
    ("pypi.org", "PyPI"),
    ("npmjs.com", "npm"),
    ("news.ycombinator.com", "Hacker News"),
    ("osv.dev", "OSV / CVE"),
    ("nvd.nist.gov", "OSV / CVE"),
    ("sec.gov", "SEC EDGAR"),
    ("bloomberg.com", "Bloomberg"),
    ("finance.yahoo.com", "Yahoo Finance"),
    ("modelcontextprotocol.io", "MCP Docs"),
    ("a2a-protocol.org", "A2A Spec"),
)


def classify_source(url: str) -> str:
    """Return a short display badge for a citation URL."""
    host = (urlparse(url).netloc or "").lower()
    for pattern, label in _SOURCE_BADGES:
        if pattern in host:
            return label
    return host.removeprefix("www.") or "Web"


def extract_sources(markdown_text: str) -> list[dict[str, str]]:
    """Extract deduplicated citation links ({title, url, badge}) from a report."""
    sources: list[dict[str, str]] = []
    seen: set[str] = set()

    for title, url in _MD_LINK_RE.findall(markdown_text or ""):
        clean_url = url.rstrip(".,;:")
        if clean_url in seen:
            continue
        seen.add(clean_url)
        sources.append(
            {
                "title": " ".join(title.split()) or clean_url,
                "url": clean_url,
                "badge": classify_source(clean_url),
            }
        )

    for match in _RAW_URL_RE.finditer(markdown_text or ""):
        clean_url = match.group("url").rstrip(".,;:")
        if clean_url in seen:
            continue
        seen.add(clean_url)
        sources.append(
            {
                "title": clean_url,
                "url": clean_url,
                "badge": classify_source(clean_url),
            }
        )

    return sources


def make_report_filename(title: str | None, thread_id: str) -> str:
    """Build a safe, readable `.md` filename for downloading a report."""
    base = (title or thread_id or "research-report").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", base).strip("-")[:50] or "research-report"
    return f"{slug}.md"


def build_markdown_export(
    *,
    report_body: str,
    thread_id: str,
    session_title: str | None = None,
    autonomy_level: str | None = None,
    max_tool_calls: int | None = None,
    metadata: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> str:
    """Wrap an assistant report with structured YAML-style metadata, sources, and trace."""
    exported_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    heading = session_title or f"Research Report ({thread_id})"
    sources = extract_sources(report_body)

    lines: list[str] = [
        f"# {heading}",
        "",
        f"- **Session ID:** `{thread_id}`",
        f"- **Exported:** {exported_at}",
    ]
    if autonomy_level:
        lines.append(f"- **Autonomy Level:** `{autonomy_level}`")
    if max_tool_calls is not None:
        lines.append(f"- **Sub-Agent Tool Budget:** `{max_tool_calls}`")
    if metadata:
        usage = metadata.get("usage") or {}
        lines.append(
            f"- **Run Metrics:** {metadata.get('elapsed_s', 0)}s | "
            f"{metadata.get('llm_calls', 0)} LLM calls | "
            f"{usage.get('input_tokens', 0)} in / {usage.get('output_tokens', 0)} out tokens"
        )

    lines.extend(["", "---", "", report_body.strip(), ""])

    if sources:
        lines.extend(["---", "", "## Extracted Sources", ""])
        for i, src in enumerate(sources, start=1):
            lines.append(f"{i}. **[{src['badge']}]** [{src['title']}]({src['url']})")
        lines.append("")

    if events:
        lines.extend(["---", "", "## Execution Event Trace", ""])
        for ev in events:
            source = ev.get("source", "orchestrator")
            msg = ev.get("message") or ev.get("event_type", "event")
            lines.append(f"- `[{source}]` {msg}")
        lines.append("")

    return "\n".join(lines)
