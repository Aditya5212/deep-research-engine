import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from src.core.events import EventType, ResearchEvent, event_bus
from src.core.policy import (
    DEFAULT_AUTONOMY_LEVEL,
    DEFAULT_MAX_TOOL_CALLS,
    parse_autonomy_level,
)
from src.research.agent import agent_context
from src.research.checkpointer import get_pool
from src.research.delegate_tool import invoke_a2a_subagent

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Run metadata collection via LangChain callbacks
# ---------------------------------------------------------------------------

class RunMetadataCollector(BaseCallbackHandler):
    """Tracks cumulative token usage, LLM calls, and per-run_id tool timings."""

    def __init__(self) -> None:
        super().__init__()
        self._t0 = time.perf_counter()
        self._tool_starts: dict[str, float] = {}
        self._tool_entries: dict[str, dict[str, Any]] = {}
        self.tool_calls: list[dict[str, Any]] = []
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.llm_calls: int = 0

    def on_llm_start(self, serialized: dict, prompts: list[str], *, run_id: UUID, **kwargs: Any) -> None:
        self.llm_calls += 1

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        if response.llm_output:
            raw = response.llm_output.get("token_usage") or response.llm_output.get("usage") or {}
            self.input_tokens += raw.get("prompt_tokens", raw.get("input_tokens", 0))
            self.output_tokens += raw.get("completion_tokens", raw.get("output_tokens", 0))
            return
        for gen_list in response.generations:
            for gen in gen_list:
                um = getattr(getattr(gen, "message", None), "usage_metadata", None)
                if um:
                    self.input_tokens += um.get("input_tokens", 0)
                    self.output_tokens += um.get("output_tokens", 0)

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID, **kwargs: Any) -> None:
        key = str(run_id)
        entry: dict[str, Any] = {
            "name": serialized.get("name", "unknown"),
            "input": str(input_str)[:500],
            "elapsed_s": None,
            "error": None,
        }
        self._tool_starts[key] = time.perf_counter()
        self._tool_entries[key] = entry
        self.tool_calls.append(entry)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        key = str(run_id)
        t0 = self._tool_starts.pop(key, None)
        entry = self._tool_entries.pop(key, None)
        if entry is not None:
            entry["elapsed_s"] = round(time.perf_counter() - t0, 3) if t0 is not None else None

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        key = str(run_id)
        t0 = self._tool_starts.pop(key, None)
        entry = self._tool_entries.pop(key, None)
        if entry is not None:
            entry["error"] = str(error)
            entry["elapsed_s"] = round(time.perf_counter() - t0, 3) if t0 is not None else None

    def to_metadata(self) -> dict[str, Any]:
        total = self.input_tokens + self.output_tokens
        return {
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": total,
            },
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "elapsed_s": round(time.perf_counter() - self._t0, 3),
        }


# ---------------------------------------------------------------------------
# Dedicated lightweight LLM session naming (runs once per new session)
# ---------------------------------------------------------------------------

_TITLE_SYSTEM_PROMPT = (
    "Generate a concise, clear 3 to 6 word title summarizing the user's research question. "
    "Return ONLY the plain title text — no quotes, no markdown, no prefix, no trailing punctuation."
)


def _fallback_title(prompt: str) -> str:
    clean = " ".join(prompt.split()).strip()
    if len(clean) <= 55:
        return clean or "Untitled Session"
    return clean[:52].rstrip() + "..."


async def generate_session_title(prompt: str) -> str:
    """Call DeepSeek once with a tiny prompt to produce a short session title."""
    try:
        model = ChatOpenAI(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            api_key=os.getenv("DEEPSEEK_API_KEY") or None,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            temperature=0.2,
            max_tokens=32,
            timeout=10.0,
        )
        resp = await model.ainvoke(
            [
                {"role": "system", "content": _TITLE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt[:600]},
            ]
        )
        raw = _extract_content(resp.content).strip()
        # Strip surrounding quotes/markdown/punctuation cleanly.
        title = " ".join(raw.replace("\n", " ").split()).strip(" \"'`#*.:;!-")
        if title:
            return title[:60]
    except Exception as exc:
        log.warning("Session title LLM generation failed (%s: %s) — using fallback", type(exc).__name__, exc)
    return _fallback_title(prompt)


async def get_saved_session_title(thread_id: str) -> str | None:
    pool = await get_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT title FROM session_titles WHERE thread_id = %s",
                (thread_id,),
            )
            row = await cur.fetchone()
    return str(row[0]) if row else None


async def save_session_title(thread_id: str, title: str) -> None:
    pool = await get_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO session_titles (thread_id, title)
                VALUES (%s, %s)
                ON CONFLICT (thread_id) DO UPDATE SET title = EXCLUDED.title
                """,
                (thread_id, title[:60]),
            )


async def ensure_session_title(thread_id: str, first_prompt: str) -> str:
    """Return existing title or generate & persist a new one via LLM."""
    existing = await get_saved_session_title(thread_id)
    if existing:
        return existing
    title = await generate_session_title(first_prompt)
    await save_session_title(thread_id, title)
    return title


# ---------------------------------------------------------------------------
# Transient error handling
# ---------------------------------------------------------------------------

_TRANSIENT_MARKERS = ("503", "429", "UNAVAILABLE", "Resource has been exhausted", "rate limit")
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0


class TransientAPIError(Exception):
    """Raised when the underlying LLM API returns a transient/retryable error."""


def _is_transient(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker.lower() in msg for marker in _TRANSIENT_MARKERS)


async def _ainvoke_with_retry(agent, input_: Any, config: dict[str, Any]) -> RunMetadataCollector:
    collector = RunMetadataCollector()
    patched = {**config, "callbacks": [*config.get("callbacks", []), collector]}
    last_exc: BaseException | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            await agent.ainvoke(input_, config=patched)
            return collector
        except Exception as exc:
            if _is_transient(exc):
                last_exc = exc
                delay = _RETRY_BASE_DELAY * (2 ** attempt)
                log.warning(
                    "Transient API error (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1,
                    _MAX_RETRIES,
                    delay,
                    exc,
                )
                if attempt < _MAX_RETRIES - 1:
                    await asyncio.sleep(delay)
                    continue
            raise
    raise TransientAPIError(str(last_exc)) from last_exc


def _extract_content(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def _collect_all_interrupts(snapshot) -> list[dict[str, Any]]:
    """Collect both orchestrator HITL interrupts and pending sub-agent interrupts."""
    interrupts: list[dict[str, Any]] = []
    for task in snapshot.tasks or []:
        for intr in task.interrupts or []:
            interrupts.append(
                {
                    "id": intr.id,
                    "value": intr.value,
                    "source": "orchestrator",
                    "context_id": None,
                    "task_id": None,
                }
            )
    pending_sub = (snapshot.values or {}).get("pending_subagent_interrupts") or {}
    for ctx_id, entry in pending_sub.items():
        if not entry:
            continue
        for intr in entry.get("interrupts") or []:
            interrupts.append(
                {
                    "id": intr.get("id", uuid.uuid4().hex),
                    "value": intr.get("value", {}),
                    "source": entry.get("source", f"subagent:{entry.get('domain', 'general')}"),
                    "context_id": ctx_id,
                    "task_id": entry.get("task_id"),
                }
            )
    return interrupts


async def _finalize_response(
    *,
    thread_id: str,
    run_id: str,
    snapshot,
    collector: RunMetadataCollector,
) -> dict[str, Any]:
    interrupts = _collect_all_interrupts(snapshot)
    metadata = collector.to_metadata()
    if interrupts:
        await event_bus.publish(
            ResearchEvent(
                thread_id=thread_id,
                run_id=run_id,
                source=interrupts[0].get("source", "orchestrator"),
                event_type=EventType.HITL_REQUIRED,
                message=f"Paused awaiting human approval ({len(interrupts)} interrupt(s))",
                data={"count": len(interrupts), "sources": [i.get("source") for i in interrupts]},
            )
        )
        return {
            "reply": None,
            "interrupted": True,
            "interrupts": interrupts,
            "metadata": metadata,
            "run_id": run_id,
        }

    messages = snapshot.values.get("messages", [])
    reply = _extract_content(messages[-1].content) if messages else ""
    await event_bus.publish(
        ResearchEvent(
            thread_id=thread_id,
            run_id=run_id,
            source="orchestrator",
            event_type=EventType.RUN_COMPLETED,
            message=f"Completed in {metadata['elapsed_s']}s",
            data=metadata,
        )
    )
    return {
        "reply": reply,
        "interrupted": False,
        "interrupts": [],
        "metadata": metadata,
        "run_id": run_id,
    }


async def chat_with_agent(
    message: str,
    thread_id: str = "default",
    *,
    autonomy_level: str = DEFAULT_AUTONOMY_LEVEL.value,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    include_tavily: bool = True,
) -> dict[str, Any]:
    """Send a user message to the orchestrator and return reply or HITL interrupt."""
    autonomy = parse_autonomy_level(autonomy_level)
    run_id = uuid.uuid4().hex[:12]
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    await event_bus.publish(
        ResearchEvent(
            thread_id=thread_id,
            run_id=run_id,
            source="orchestrator",
            event_type=EventType.RUN_STARTED,
            message=f"Started research ({autonomy.value}, budget={max_tool_calls})",
            data={
                "autonomy_level": autonomy.value,
                "max_tool_calls": max_tool_calls,
                "include_tavily": include_tavily,
            },
        )
    )

    # Launch lightweight LLM session naming concurrently only on first prompt.
    existing_title = await get_saved_session_title(thread_id)
    title_task: asyncio.Task[str] | None = (
        asyncio.create_task(generate_session_title(message))
        if not existing_title
        else None
    )

    try:
        async with agent_context(autonomy_level=autonomy) as agent:
            collector = await _ainvoke_with_retry(
                agent,
                {
                    "messages": [{"role": "user", "content": message}],
                    "autonomy_level": autonomy.value,
                    "max_tool_calls": max_tool_calls,
                    "include_tavily": include_tavily,
                    "run_id": run_id,
                },
                config,
            )
            snapshot = await agent.aget_state(config)
    except Exception as exc:
        if title_task is not None:
            title_task.cancel()
        await event_bus.publish(
            ResearchEvent(
                thread_id=thread_id,
                run_id=run_id,
                source="orchestrator",
                event_type=EventType.ERROR,
                message=f"Run failed: {type(exc).__name__}",
                data={"error": str(exc)},
            )
        )
        raise

    if title_task is not None:
        try:
            title = await title_task
            await save_session_title(thread_id, title)
        except Exception as exc:
            log.warning("Could not persist session title for %s: %s", thread_id, exc)

    return await _finalize_response(
        thread_id=thread_id,
        run_id=run_id,
        snapshot=snapshot,
        collector=collector,
    )


async def get_pending_interrupts(thread_id: str) -> list[dict[str, Any]]:
    """Return pending orchestrator + sub-agent HITL interrupts without invoking the agent."""
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    async with agent_context() as agent:
        snapshot = await agent.aget_state(config)
    return _collect_all_interrupts(snapshot)


async def resume_agent(
    thread_id: str,
    decisions: list[dict[str, Any]],
    *,
    target_context_id: str | None = None,
) -> dict[str, Any]:
    """Resume either an orchestrator HITL interrupt or a paused sub-agent HITL interrupt."""
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    async with agent_context() as agent:
        snapshot = await agent.aget_state(config)
        state_vals = snapshot.values or {}
        autonomy = parse_autonomy_level(state_vals.get("autonomy_level"))
        max_tool_calls = int(state_vals.get("max_tool_calls") or DEFAULT_MAX_TOOL_CALLS)
        include_tavily = state_vals.get("include_tavily", True)
        run_id = state_vals.get("run_id") or uuid.uuid4().hex[:12]
        pending_sub = state_vals.get("pending_subagent_interrupts") or {}

    # Check if the orchestrator itself has paused LangGraph interrupts.
    has_orch_interrupt = any(
        getattr(t, "interrupts", None) for t in (snapshot.tasks or [])
    )

    # Route to sub-agent resume when explicitly targeted or when only a sub-agent is paused.
    sub_ctx_id = target_context_id or (
        next(iter(pending_sub.keys()), None) if (pending_sub and not has_orch_interrupt) else None
    )

    if sub_ctx_id and sub_ctx_id in pending_sub:
        entry = pending_sub[sub_ctx_id]
        domain = entry.get("domain", "general")
        await event_bus.publish(
            ResearchEvent(
                thread_id=thread_id,
                run_id=run_id,
                source=f"subagent:{domain}",
                event_type=EventType.HITL_RESOLVED,
                message=f"Forwarding {len(decisions)} decision(s) to [{domain}] sub-agent",
                data={"context_id": sub_ctx_id, "domain": domain},
            )
        )
        sub_response = await invoke_a2a_subagent(
            sub_question=entry.get("sub_question", ""),
            domain=domain,
            context_id=sub_ctx_id,
            parent_thread_id=thread_id,
            run_id=run_id,
            autonomy_level=autonomy.value,
            max_tool_calls=max_tool_calls,
            include_tavily=include_tavily,
            resume_decisions=decisions,
        )

        async with agent_context(autonomy_level=autonomy) as agent:
            if sub_response.get("status") == "input_required":
                await agent.aupdate_state(
                    config,
                    {
                        "pending_subagent_interrupts": {
                            sub_ctx_id: {
                                **entry,
                                "task_id": sub_response.get("task_id"),
                                "interrupts": sub_response.get("interrupts", []),
                            }
                        }
                    },
                )
                updated_snapshot = await agent.aget_state(config)
                return await _finalize_response(
                    thread_id=thread_id,
                    run_id=run_id,
                    snapshot=updated_snapshot,
                    collector=RunMetadataCollector(),
                )

            await event_bus.publish(
                ResearchEvent(
                    thread_id=thread_id,
                    run_id=run_id,
                    source="orchestrator",
                    event_type=EventType.SYNTHESIZING,
                    message=f"Synthesizing findings returned from [{domain}] sub-agent",
                )
            )
            collector = await _ainvoke_with_retry(
                agent,
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"The [{domain}] sub-agent (context_id={sub_ctx_id}) has completed "
                                f"after human approval. Findings JSON:\n{json.dumps(sub_response)}\n\n"
                                "Continue or synthesize the final cited report."
                            ),
                        }
                    ],
                    "pending_subagent_interrupts": {sub_ctx_id: None},
                    "delegated_tasks": {
                        sub_response.get("task_id", uuid.uuid4().hex): {
                            "sub_question": entry.get("sub_question", ""),
                            "domain": domain,
                            "context_id": sub_ctx_id,
                            "status": "completed",
                            "confidence": sub_response.get("confidence", "low"),
                        }
                    },
                },
                config,
            )
            updated_snapshot = await agent.aget_state(config)
            return await _finalize_response(
                thread_id=thread_id,
                run_id=run_id,
                snapshot=updated_snapshot,
                collector=collector,
            )

    # Otherwise resume the orchestrator's own HITL interrupt.
    await event_bus.publish(
        ResearchEvent(
            thread_id=thread_id,
            run_id=run_id,
            source="orchestrator",
            event_type=EventType.HITL_RESOLVED,
            message=f"Resuming orchestrator with {len(decisions)} decision(s)",
        )
    )
    async with agent_context(autonomy_level=autonomy) as agent:
        collector = await _ainvoke_with_retry(
            agent,
            Command(resume={"decisions": decisions}),
            config,
        )
        updated_snapshot = await agent.aget_state(config)

    return await _finalize_response(
        thread_id=thread_id,
        run_id=run_id,
        snapshot=updated_snapshot,
        collector=collector,
    )


def _strip_msg_metadata(msg) -> dict:
    d = msg.model_dump()
    d.pop("response_metadata", None)
    d.pop("usage_metadata", None)
    return d


def _snapshot_to_dict(snapshot) -> dict[str, Any]:
    values = dict(snapshot.values)
    if "messages" in values:
        values["messages"] = [_strip_msg_metadata(m) for m in values["messages"]]
    return {
        "values": values,
        "next": list(snapshot.next),
        "config": snapshot.config,
        "metadata": snapshot.metadata,
        "created_at": snapshot.created_at,
        "parent_config": snapshot.parent_config,
        "tasks": [
            {"id": t.id, "name": t.name, "error": str(t.error) if t.error else None}
            for t in (snapshot.tasks or [])
        ],
    }


async def get_thread_state(thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    if checkpoint_id:
        config["configurable"]["checkpoint_id"] = checkpoint_id
    async with agent_context() as agent:
        snapshot = await agent.aget_state(config)
    return _snapshot_to_dict(snapshot)


async def get_thread_history(thread_id: str) -> list[dict[str, Any]]:
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    async with agent_context() as agent:
        history = []
        async for snapshot in agent.aget_state_history(config):
            history.append(_snapshot_to_dict(snapshot))
    return history


async def list_sessions(limit: int = 30) -> list[dict[str, Any]]:
    """List saved orchestrator sessions from Postgres ordered by most recent checkpoint."""
    capped = max(1, min(100, limit))
    pool = await get_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT c.thread_id,
                       MAX(c.checkpoint_id) AS latest_checkpoint_id,
                       COUNT(*) AS checkpoint_count,
                       t.title AS saved_title
                FROM checkpoints c
                LEFT JOIN session_titles t ON t.thread_id = c.thread_id
                WHERE c.checkpoint_ns = ''
                GROUP BY c.thread_id, t.title
                ORDER BY latest_checkpoint_id DESC
                LIMIT %s
                """,
                (capped * 4,),
            )
            rows = await cur.fetchall()

    sessions: list[dict[str, Any]] = []
    async with agent_context() as agent:
        for thread_id, latest_cp_id, cp_count, saved_title in rows:
            preview = ""
            message_count = 0
            autonomy_level = DEFAULT_AUTONOMY_LEVEL.value
            created_at = None
            try:
                snap = await agent.aget_state(
                    {"configurable": {"thread_id": thread_id}}
                )
                vals = snap.values or {}
                # Skip internal A2A sub-agent threads sharing the same Postgres DB.
                if "run_id" not in vals and "autonomy_level" not in vals:
                    continue
                msgs = vals.get("messages") or []
                message_count = len(msgs)
                autonomy_level = vals.get("autonomy_level") or autonomy_level
                created_at = snap.created_at
                if not saved_title:
                    for m in msgs:
                        if getattr(m, "type", "") == "human":
                            text = _extract_content(getattr(m, "content", "")).strip()
                            if text:
                                preview = (text[:67] + "...") if len(text) > 70 else text
                                break
            except Exception as exc:
                log.debug("Could not preview session %s: %s", thread_id, exc)

            sessions.append(
                {
                    "thread_id": thread_id,
                    "title": saved_title or preview or thread_id,
                    "message_count": message_count,
                    "checkpoint_count": int(cp_count),
                    "autonomy_level": autonomy_level,
                    "updated_at": created_at,
                    "latest_checkpoint_id": latest_cp_id,
                }
            )
            if len(sessions) >= capped:
                break
    return sessions
