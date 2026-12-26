import asyncio
import os
from contextlib import asynccontextmanager
from typing import Annotated, AsyncGenerator

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import InjectedState

from src.core.policy import (
    DEFAULT_AUTONOMY_LEVEL,
    AutonomyLevel,
    build_orchestrator_interrupts,
    parse_autonomy_level,
)
from src.research.checkpointer import get_checkpointer
from src.research.delegate_tool import delegate_research_task
from src.research.state import ResearchAgentState

load_dotenv()

_agents: dict[AutonomyLevel, object] = {}
_agent_lock = asyncio.Lock()


@tool("list_delegated_tasks")
def list_delegated_tasks(
    state: Annotated[ResearchAgentState, InjectedState],
) -> dict:
    """
    Return all research tasks delegated to A2A sub-agents in this session.

    Output is a dict keyed by A2A task_id containing sub_question, domain,
    context_id, status, confidence, and delegated_at.
    """
    return state.get("delegated_tasks") or {}


SYSTEM_PROMPT = """You are a deep research orchestrator. You do NOT have direct web search or MCP tools.
All external knowledge gathering is performed exclusively by specialized A2A domain sub-agents.

Available sub-agent domains (each is routed to read-only knowledge MCPs):
- `tech`: Technical Due Diligence — arXiv papers, GitHub repos/READMEs, PyPI & npm package metadata, Hacker News discussions, OSV/CVE security advisories, plus optional Tavily web search
- `finance`: SEC EDGAR filings (10-K, 10-Q, 8-K, XBRL facts), plus optional Tavily web search
- `medical`: arXiv (q-bio) research papers, plus optional Tavily web search
- `legal`: SEC filings, regulatory disclosures & OSV/CVE advisories, plus optional Tavily web search
- `general`: all free knowledge MCPs + optional Tavily web search

## Workflow
1. Call `list_delegated_tasks` first when continuing a session to see prior threads.
2. Decompose the user's question into focused domain sub-questions.
3. Delegate via `delegate_research_task` (you may issue multiple calls in parallel for distinct domains).
   - Omit `context_id` for a fresh isolated research thread.
   - Pass an existing `context_id` to dig deeper using that sub-agent's prior memory.
4. If a sub-agent returns `status: "input_required"`, stop calling tools immediately and wait for the user's HITL decision.
5. Once all findings return, synthesize a well-structured, **cited** Markdown report with:
   - Executive Summary
   - Key Findings (cross-validated across domains)
   - Remaining Gaps / Contradictions
   - Numbered Sources list (exact URLs/titles from citations; never fabricate URLs or figures)

For simple greetings or meta-questions that need no research, answer directly without delegating.
"""


def _build_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=os.getenv("DEEPSEEK_API_KEY") or None,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0.5,
        max_tokens=int(os.getenv("DEEPSEEK_MAX_TOKENS", "8192")),
    )


async def _build_agent(checkpointer, autonomy: AutonomyLevel):
    interrupt_on = build_orchestrator_interrupts(autonomy)
    middlewares = (
        [HumanInTheLoopMiddleware(interrupt_on=interrupt_on)] if interrupt_on else []
    )
    return create_agent(
        model=_build_model(),
        tools=[delegate_research_task, list_delegated_tasks],
        checkpointer=checkpointer,
        state_schema=ResearchAgentState,
        system_prompt=SYSTEM_PROMPT,
        middleware=middlewares,
    )


async def get_base_agent(
    autonomy_level: str | AutonomyLevel = DEFAULT_AUTONOMY_LEVEL,
):
    """Return the cached orchestrator agent for the requested autonomy level."""
    autonomy = parse_autonomy_level(autonomy_level)
    if autonomy not in _agents:
        async with _agent_lock:
            if autonomy not in _agents:
                checkpointer = await get_checkpointer()
                _agents[autonomy] = await _build_agent(checkpointer, autonomy)
    return _agents[autonomy]


async def close_agent() -> None:
    """Clear cached orchestrator agents."""
    _agents.clear()


@asynccontextmanager
async def agent_context(
    autonomy_level: str | AutonomyLevel = DEFAULT_AUTONOMY_LEVEL,
) -> AsyncGenerator:
    """Async context manager that yields the orchestrator for an autonomy level."""
    agent = await get_base_agent(autonomy_level=autonomy_level)
    yield agent
