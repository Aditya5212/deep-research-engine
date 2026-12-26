import time
import traceback
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import AsyncGenerator

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain.mcp import MCPAdapter
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI

from a2a_server.app_logger import get_logger
from a2a_server.checkpointer import get_checkpointer
from a2a_server.config import settings
from a2a_server.events import event_publisher
from a2a_server.policy import (
    DEFAULT_AUTONOMY_LEVEL,
    DEFAULT_MAX_TOOL_CALLS,
    AutonomyLevel,
    build_subagent_interrupts,
    filter_tools_for_domain,
    parse_autonomy_level,
)

# Standalone MCP server URL — set MCP_SERVER_URL in .env to override.
MCP_SERVER_URL = settings.mcp_server_url

logger = get_logger("a2a.agent")

# Module start timestamp — log for debugging/deployment audits
_MODULE_START_TIME = datetime.now(UTC).isoformat()
logger.info("[AGENT START] module_start_time=%s", _MODULE_START_TIME)

# --- Domain-specific system prompts ---
DOMAIN_PROMPTS = {
    "finance": (
        "You are a financial research analyst. Prioritize SEC EDGAR filings (10-K, 10-Q, 8-K, "
        "XBRL company facts) and authoritative financial sources. Always cite exact filing/source authority."
    ),
    "medical": (
        "You are a biomedical researcher. Prioritize peer-reviewed papers (arXiv q-bio, PubMed, "
        "clinical data). Flag any non-peer-reviewed or preprint sources explicitly."
    ),
    "tech": (
        "You are a technical research analyst. Prioritize arXiv papers, GitHub repositories/READMEs, "
        "official documentation, and credible technical publications."
    ),
    "legal": (
        "You are a legal/regulatory research specialist. Prioritize official filings, statutes, "
        "and SEC disclosures. Always note jurisdiction and effective dates."
    ),
    "general": (
        "You are a deep research analyst. Gather information from multiple authoritative sources "
        "(preferring free knowledge MCPs before paid web search), cross-validate claims, and flag gaps."
    ),
}

# Singleton native LangChain MCPAdapter (backed by FastMCP 4)
_mcp_adapter: MCPAdapter | None = None


def _extract_tool_call(request) -> tuple[str, dict, str]:
    tool_call = request.tool_call
    if isinstance(tool_call, dict):
        return (
            tool_call.get("name", "?"),
            tool_call.get("args", {}),
            tool_call.get("id", ""),
        )
    return (
        getattr(tool_call, "name", "?"),
        getattr(tool_call, "args", {}),
        getattr(tool_call, "id", ""),
    )


class ToolBudgetAndEventMiddleware(AgentMiddleware):
    """Enforces per-run tool budgets and streams live tool lifecycle events to Kafka."""

    def __init__(
        self,
        *,
        domain: str,
        parent_thread_id: str,
        run_id: str,
        max_tool_calls: int,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.parent_thread_id = parent_thread_id
        self.run_id = run_id
        self.max_tool_calls = max(1, max_tool_calls)
        self.calls_used = 0

    async def awrap_tool_call(self, request, handler):
        tool_name, tool_args, tool_call_id = _extract_tool_call(request)

        if self.calls_used >= self.max_tool_calls:
            msg = (
                f"Tool budget reached ({self.max_tool_calls}/{self.max_tool_calls} calls used). "
                "Stop calling tools and synthesize findings from the evidence already gathered, "
                "explicitly listing any remaining gaps."
            )
            logger.warning("[BUDGET] %s blocked | domain=%s | %s", tool_name, self.domain, msg)
            await event_publisher.emit(
                thread_id=self.parent_thread_id,
                run_id=self.run_id,
                domain=self.domain,
                event_type="tool_error",
                message=f"[{self.domain}] Budget limit reached before calling {tool_name}",
                data={"tool": tool_name, "calls_used": self.calls_used, "max_tool_calls": self.max_tool_calls},
            )
            return ToolMessage(content=msg, tool_call_id=tool_call_id)

        self.calls_used += 1
        t0 = time.perf_counter()
        logger.info(
            "[TOOL CALL %d/%d] domain=%s %s args=%s",
            self.calls_used,
            self.max_tool_calls,
            self.domain,
            tool_name,
            tool_args,
        )
        await event_publisher.emit(
            thread_id=self.parent_thread_id,
            run_id=self.run_id,
            domain=self.domain,
            event_type="tool_started",
            message=f"[{self.domain}] Calling {tool_name} ({self.calls_used}/{self.max_tool_calls})",
            data={"tool": tool_name, "args": tool_args, "call_index": self.calls_used, "max_tool_calls": self.max_tool_calls},
        )
        try:
            result = await handler(request)
            elapsed = round(time.perf_counter() - t0, 3)
            await event_publisher.emit(
                thread_id=self.parent_thread_id,
                run_id=self.run_id,
                domain=self.domain,
                event_type="tool_finished",
                message=f"[{self.domain}] {tool_name} finished in {elapsed:.2f}s",
                data={"tool": tool_name, "elapsed_s": elapsed, "call_index": self.calls_used},
            )
            return result
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            await event_publisher.emit(
                thread_id=self.parent_thread_id,
                run_id=self.run_id,
                domain=self.domain,
                event_type="tool_error",
                message=f"[{self.domain}] {tool_name} failed: {type(exc).__name__}",
                data={"tool": tool_name, "elapsed_s": elapsed, "error": str(exc)},
            )
            raise


async def get_researcher_agent(
    domain: str = "general",
    *,
    autonomy_level: str | AutonomyLevel = DEFAULT_AUTONOMY_LEVEL,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    include_tavily: bool = True,
    parent_thread_id: str = "",
    run_id: str = "",
):
    """Build a LangChain v1 domain researcher agent with domain MCP routing and HITL."""
    autonomy = parse_autonomy_level(autonomy_level)
    model = ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key or None,
        base_url=settings.deepseek_base_url,
        temperature=0.5,
        max_tokens=settings.deepseek_max_tokens,
    )

    system_prompt = f"""{DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["general"])}

Your job is to research a single sub-question deeply within a strict budget of {max_tool_calls} tool calls.
Prefer free knowledge tools (arXiv, GitHub, SEC EDGAR) before paid web search when available.
For each search iteration:
1. Generate targeted queries based on the sub-question and any identified gaps
2. Search and analyze retrieved sources
3. Extract key claims with confidence (high/medium/low)
4. Identify remaining gaps
5. Stop when: 3+ independent sources agree OR budget is reached

Always return valid JSON only:
{{
  "findings": "...",
  "citations": [{{"url": "...", "title": "...", "claim": "..."}}],
  "confidence": "high|medium|low",
  "identified_gaps": ["..."]
}}
"""

    global _mcp_adapter
    if _mcp_adapter is None:
        logger.info("[MCP] No active adapter — connecting to %s", MCP_SERVER_URL)
        try:
            _mcp_adapter = MCPAdapter(MCP_SERVER_URL)
            await _mcp_adapter.__aenter__()
            logger.info("[MCP] MCPAdapter connected to standalone MCP server")
        except Exception as exc:
            _mcp_adapter = None
            logger.error(
                "[MCP] MCPAdapter initialization failed: %s: %s\n%s",
                type(exc).__name__,
                exc,
                traceback.format_exc(),
            )
            raise RuntimeError(f"MCP server initialization failed: {exc}") from exc
    else:
        logger.debug("[MCP] Reusing existing MCPAdapter session")

    try:
        all_tools = await _mcp_adapter.list_tools()
        tools = filter_tools_for_domain(all_tools, domain, include_tavily=include_tavily)
        tool_names = [t.name for t in tools]
        logger.info(
            "[MCP] Domain=%s autonomy=%s include_tavily=%s | selected %d/%d tools: %s",
            domain,
            autonomy.value,
            include_tavily,
            len(tools),
            len(all_tools),
            tool_names,
        )
    except Exception as exc:
        logger.error(
            "[MCP] list_tools failed: %s: %s\n%s",
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        raise RuntimeError(f"Failed to load MCP tools: {exc}") from exc

    try:
        checkpointer = await get_checkpointer()
    except Exception as exc:
        logger.error(
            "[CHECKPOINTER] Initialization failed: %s: %s\n%s",
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        raise RuntimeError(f"Checkpointer initialization failed: {exc}") from exc

    interrupt_on = build_subagent_interrupts(autonomy, tool_names)
    middlewares: list[AgentMiddleware] = [
        ToolBudgetAndEventMiddleware(
            domain=domain,
            parent_thread_id=parent_thread_id,
            run_id=run_id,
            max_tool_calls=max_tool_calls,
        )
    ]
    if interrupt_on:
        middlewares.append(HumanInTheLoopMiddleware(interrupt_on=interrupt_on))

    try:
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt=system_prompt,
            middleware=middlewares,
            checkpointer=checkpointer,
        )
        logger.info(
            "[AGENT] create_agent complete | domain=%s | autonomy=%s | tools=%d | hitl_tools=%s",
            domain,
            autonomy.value,
            len(tools),
            list(interrupt_on.keys()),
        )
    except Exception as exc:
        logger.error(
            "[AGENT] create_agent failed for domain=%s: %s: %s\n%s",
            domain,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        raise RuntimeError(f"Agent creation failed for domain={domain}: {exc}") from exc

    return agent


@asynccontextmanager
async def researcher_agent_context(
    domain: str = "general",
    *,
    autonomy_level: str | AutonomyLevel = DEFAULT_AUTONOMY_LEVEL,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    include_tavily: bool = True,
    parent_thread_id: str = "",
    run_id: str = "",
) -> AsyncGenerator:
    """Async context manager that yields the domain researcher agent."""
    logger.info(
        "[CTX] Entering researcher_agent_context | domain=%s | autonomy=%s",
        domain,
        autonomy_level,
    )
    agent = await get_researcher_agent(
        domain=domain,
        autonomy_level=autonomy_level,
        max_tool_calls=max_tool_calls,
        include_tavily=include_tavily,
        parent_thread_id=parent_thread_id,
        run_id=run_id,
    )
    try:
        yield agent
    finally:
        logger.info("[CTX] Exiting researcher_agent_context for domain=%s", domain)


async def close_agent() -> None:
    """Close the MCPAdapter session if it was initialized."""
    global _mcp_adapter
    if _mcp_adapter is None:
        return
    try:
        await _mcp_adapter.__aexit__(None, None, None)
        logger.info("[MCP] MCPAdapter closed")
    except Exception as exc:
        logger.warning(
            "[MCP] MCPAdapter close failed: %s: %s", type(exc).__name__, exc
        )
    finally:
        _mcp_adapter = None
