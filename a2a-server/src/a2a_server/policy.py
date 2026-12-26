"""Autonomy level, HITL rules, and domain tool routing for A2A sub-agents."""

from __future__ import annotations

from enum import Enum

from langchain.agents.middleware import InterruptOnConfig


class AutonomyLevel(str, Enum):
    SUPERVISED = "supervised"
    BALANCED = "balanced"
    AUTONOMOUS = "autonomous"


DEFAULT_AUTONOMY_LEVEL = AutonomyLevel.BALANCED
DEFAULT_MAX_TOOL_CALLS = 8

FREE_KNOWLEDGE_TOOLS: frozenset[str] = frozenset(
    {
        "arxiv_search",
        "arxiv_get_paper",
        "github_search_repos",
        "github_search_code",
        "github_get_readme",
        "sec_search_companies",
        "sec_get_filings",
        "sec_get_company_facts",
        "pypi_get_package",
        "npm_get_package",
        "npm_search_packages",
        "hn_search_stories",
        "hn_get_comments",
        "osv_check_package",
        "osv_get_vulnerability",
    }
)
PAID_SEARCH_TOOLS: frozenset[str] = frozenset({"tavily_search", "tavily_map"})
EXPENSIVE_TOOLS: frozenset[str] = frozenset(
    {"tavily_extract", "tavily_crawl", "tavily_research"}
)

# Domain -> allowed free knowledge MCP tools (Tavily added separately if enabled).
DOMAIN_TOOL_ALLOWLIST: dict[str, frozenset[str]] = {
    "tech": frozenset(
        {
            "arxiv_search",
            "arxiv_get_paper",
            "github_search_repos",
            "github_search_code",
            "github_get_readme",
            "pypi_get_package",
            "npm_get_package",
            "npm_search_packages",
            "hn_search_stories",
            "hn_get_comments",
            "osv_check_package",
            "osv_get_vulnerability",
        }
    ),
    "finance": frozenset(
        {
            "sec_search_companies",
            "sec_get_filings",
            "sec_get_company_facts",
        }
    ),
    "medical": frozenset({"arxiv_search", "arxiv_get_paper"}),
    "legal": frozenset(
        {
            "sec_search_companies",
            "sec_get_filings",
            "osv_check_package",
            "osv_get_vulnerability",
        }
    ),
    "general": FREE_KNOWLEDGE_TOOLS,
}


def parse_autonomy_level(value: str | AutonomyLevel | None) -> AutonomyLevel:
    if isinstance(value, AutonomyLevel):
        return value
    if isinstance(value, str):
        try:
            return AutonomyLevel(value.strip().lower())
        except ValueError:
            pass
    return DEFAULT_AUTONOMY_LEVEL


def filter_tools_for_domain(
    tools: list,
    domain: str,
    *,
    include_tavily: bool = True,
) -> list:
    """Keep only read-only knowledge tools relevant to the given domain."""
    allowed_free = DOMAIN_TOOL_ALLOWLIST.get(domain, FREE_KNOWLEDGE_TOOLS)
    selected = []
    for tool in tools:
        name = getattr(tool, "name", "")
        if name == "tavily_research":
            # High-level Tavily research agent conflicts with sub-agent loop.
            continue
        if name in allowed_free:
            selected.append(tool)
        elif include_tavily and (name in PAID_SEARCH_TOOLS or name in EXPENSIVE_TOOLS):
            selected.append(tool)
    return selected


def build_subagent_interrupts(
    autonomy: AutonomyLevel,
    tool_names: list[str],
) -> dict[str, bool | InterruptOnConfig]:
    """Return HITL interrupt rules for a domain sub-agent based on autonomy level."""
    interrupts: dict[str, bool | InterruptOnConfig] = {}
    for name in tool_names:
        if autonomy == AutonomyLevel.SUPERVISED:
            interrupts[name] = InterruptOnConfig(
                allowed_decisions=["approve", "edit", "reject"],
                description=f"[supervised] Sub-agent requested tool `{name}`. Review args before executing.",
            )
        elif autonomy == AutonomyLevel.BALANCED:
            if name in EXPENSIVE_TOOLS:
                interrupts[name] = InterruptOnConfig(
                    allowed_decisions=["approve", "edit", "reject"],
                    description=f"[balanced] Sub-agent requested expensive/broad tool `{name}`. Review before running.",
                )
        elif autonomy == AutonomyLevel.AUTONOMOUS:
            if name in {"tavily_crawl", "tavily_research"}:
                interrupts[name] = InterruptOnConfig(
                    allowed_decisions=["approve", "edit", "reject"],
                    description=f"[autonomous] Sub-agent requested broad crawl `{name}`. Confirm scope before running.",
                )
    return interrupts
