"""Autonomy levels and HITL policy definitions for the orchestrator and sub-agents."""

from __future__ import annotations

from enum import Enum
from typing import Any

from langchain.agents.middleware import InterruptOnConfig


class AutonomyLevel(str, Enum):
    """Controls how aggressively the system pauses for human-in-the-loop approval."""

    SUPERVISED = "supervised"
    BALANCED = "balanced"
    AUTONOMOUS = "autonomous"


AUTONOMY_DESCRIPTIONS: dict[AutonomyLevel, dict[str, str]] = {
    AutonomyLevel.SUPERVISED: {
        "label": "Supervised (Always Ask)",
        "description": (
            "Asks for approval before every delegation in the orchestrator and "
            "before every knowledge/web tool call inside sub-agents."
        ),
    },
    AutonomyLevel.BALANCED: {
        "label": "Balanced (Default)",
        "description": (
            "Orchestrator asks before delegating to a sub-agent. Inside sub-agents, "
            "free read-only MCPs (arXiv, GitHub, SEC EDGAR) and basic Tavily search "
            "auto-run within budget; extract/crawl require approval."
        ),
    },
    AutonomyLevel.AUTONOMOUS: {
        "label": "Autonomous (Auto-Proceed)",
        "description": (
            "Auto-approves delegations and knowledge tool calls within the search "
            "budget. Only pauses for broad website crawls or high-impact Tavily research."
        ),
    },
}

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


def parse_autonomy_level(value: str | AutonomyLevel | None) -> AutonomyLevel:
    """Safely parse a string into AutonomyLevel, falling back to DEFAULT_AUTONOMY_LEVEL."""
    if isinstance(value, AutonomyLevel):
        return value
    if isinstance(value, str):
        try:
            return AutonomyLevel(value.strip().lower())
        except ValueError:
            pass
    return DEFAULT_AUTONOMY_LEVEL


def build_orchestrator_interrupts(
    autonomy: AutonomyLevel,
) -> dict[str, bool | InterruptOnConfig]:
    """Return HITL interrupt rules for the orchestrator agent.

    Note: The orchestrator has no direct MCP tools — all external search tools
    belong exclusively to domain A2A sub-agents.
    """
    if autonomy == AutonomyLevel.AUTONOMOUS:
        return {}
    return {
        "delegate_research_task": InterruptOnConfig(
            allowed_decisions=["approve", "edit", "reject"],
            description=(
                f"[{autonomy.value}] Domain research delegation requested. "
                "Review the sub-question, domain, and tool budget before spawning the A2A sub-agent."
            ),
        ),
    }


def list_autonomy_options() -> list[dict[str, Any]]:
    """Serialize autonomy options for API/UI consumption."""
    return [
        {"value": level.value, **AUTONOMY_DESCRIPTIONS[level]}
        for level in AutonomyLevel
    ]
