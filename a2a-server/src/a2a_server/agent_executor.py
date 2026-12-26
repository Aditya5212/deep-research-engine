import json
import time
import traceback
import uuid
from typing import Any

from a2a.helpers.proto_helpers import (
    MessageToDict,
    new_data_artifact_update_event,
    new_task,
    new_text_status_update_event,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import TaskState
from langgraph.types import Command

from a2a_server.agent import researcher_agent_context
from a2a_server.app_logger import get_logger
from a2a_server.events import event_publisher
from a2a_server.policy import DEFAULT_AUTONOMY_LEVEL, DEFAULT_MAX_TOOL_CALLS

logger = get_logger("a2a.executor")


def _extract_metadata(raw_metadata) -> dict[str, Any]:
    """Normalize A2A 1.0 protobuf Struct or dict metadata to a plain dict."""
    if raw_metadata is None:
        return {}
    if isinstance(raw_metadata, dict):
        return raw_metadata
    return MessageToDict(raw_metadata)


def _extract_content(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def _collect_interrupts(snapshot) -> list[dict[str, Any]]:
    interrupts: list[dict[str, Any]] = []
    for task in getattr(snapshot, "tasks", None) or []:
        for intr in getattr(task, "interrupts", None) or []:
            interrupts.append({"id": intr.id, "value": intr.value})
    return interrupts


class ResearchAgentExecutor(AgentExecutor):
    """A2A AgentExecutor with streaming Kafka events and sub-agent HITL support."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or str(uuid.uuid4())
        context_id = context.context_id or str(uuid.uuid4())
        user_message = context.get_user_input()
        metadata = _extract_metadata(context.metadata)

        domain = str(metadata.get("domain", "general"))
        parent_thread_id = str(metadata.get("parent_thread_id", ""))
        run_id = str(metadata.get("run_id", ""))
        autonomy_level = str(metadata.get("autonomy_level", DEFAULT_AUTONOMY_LEVEL.value))
        max_tool_calls = int(metadata.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS))
        include_tavily = bool(metadata.get("include_tavily", True))
        resume_decisions = metadata.get("resume_decisions")

        logger.info(
            "[TASK:%s] >>> Execute | domain=%s | autonomy=%s | budget=%d | resume=%s | q=%r",
            task_id,
            domain,
            autonomy_level,
            max_tool_calls,
            bool(resume_decisions),
            user_message,
        )

        # Required in A2A 1.0 before status/artifact events.
        if context.current_task is None:
            history = [context.message] if context.message else None
            await event_queue.enqueue_event(
                new_task(
                    task_id=task_id,
                    context_id=context_id,
                    state=TaskState.TASK_STATE_SUBMITTED,
                    history=history,
                )
            )

        await event_queue.enqueue_event(
            new_text_status_update_event(
                task_id,
                context_id,
                TaskState.TASK_STATE_WORKING,
                f"[{domain}] {'Resuming' if resume_decisions else 'Starting'} research",
            )
        )
        await event_publisher.emit(
            thread_id=parent_thread_id,
            run_id=run_id,
            domain=domain,
            event_type="hitl_resolved" if resume_decisions else "subagent_started",
            message=(
                f"[{domain}] Resumed with human decision"
                if resume_decisions
                else f"[{domain}] Sub-agent started ({autonomy_level}, budget={max_tool_calls})"
            ),
            data={"task_id": task_id, "context_id": context_id, "domain": domain},
        )

        t_start = time.perf_counter()
        config = {"configurable": {"thread_id": context_id}}
        agent_input: Any = (
            Command(resume={"decisions": resume_decisions})
            if resume_decisions
            else {"messages": [{"role": "user", "content": user_message}]}
        )

        try:
            async with researcher_agent_context(
                domain=domain,
                autonomy_level=autonomy_level,
                max_tool_calls=max_tool_calls,
                include_tavily=include_tavily,
                parent_thread_id=parent_thread_id,
                run_id=run_id,
            ) as agent:
                async for chunk in agent.astream(
                    agent_input,
                    config=config,
                    stream_mode="updates",
                ):
                    if not isinstance(chunk, dict):
                        continue
                    for node_name in chunk.keys():
                        if node_name == "model":
                            await event_publisher.emit(
                                thread_id=parent_thread_id,
                                run_id=run_id,
                                domain=domain,
                                event_type="planning",
                                message=f"[{domain}] Reasoning next step...",
                                data={"task_id": task_id, "context_id": context_id},
                            )

                snapshot = await agent.aget_state(config)

            elapsed = time.perf_counter() - t_start
            interrupts = _collect_interrupts(snapshot)

            if interrupts:
                logger.info(
                    "[TASK:%s] Sub-agent paused for HITL (%d interrupts) | elapsed=%.2fs",
                    task_id,
                    len(interrupts),
                    elapsed,
                )
                await event_publisher.emit(
                    thread_id=parent_thread_id,
                    run_id=run_id,
                    domain=domain,
                    event_type="hitl_required",
                    message=f"[{domain}] Sub-agent paused awaiting approval",
                    data={
                        "task_id": task_id,
                        "context_id": context_id,
                        "domain": domain,
                        "interrupts": interrupts,
                    },
                )
                await event_queue.enqueue_event(
                    new_data_artifact_update_event(
                        task_id=task_id,
                        context_id=context_id,
                        name="research_hitl_interrupt",
                        data={
                            "status": "input_required",
                            "domain": domain,
                            "context_id": context_id,
                            "task_id": task_id,
                            "interrupts": interrupts,
                        },
                        last_chunk=True,
                        artifact_id=uuid.uuid4().hex,
                    )
                )
                await event_queue.enqueue_event(
                    new_text_status_update_event(
                        task_id,
                        context_id,
                        TaskState.TASK_STATE_INPUT_REQUIRED,
                        f"[{domain}] Approval required for sub-agent tool call",
                    )
                )
                return

            findings = None
            messages = snapshot.values.get("messages", [])
            for msg in reversed(messages):
                if getattr(msg, "content", None) and not getattr(msg, "tool_calls", None):
                    findings = _extract_content(msg.content)
                    break

            logger.info(
                "[TASK:%s] Completed | domain=%s | elapsed=%.2fs | has_findings=%s",
                task_id,
                domain,
                elapsed,
                findings is not None,
            )

            # Parse findings JSON (also tolerate ```json fenced blocks).
            parsed: dict[str, Any]
            try:
                raw_text = (findings or "").strip()
                if raw_text.startswith("```"):
                    raw_text = raw_text.strip("`").removeprefix("json").strip()
                parsed = json.loads(raw_text) if raw_text else {}
                if not isinstance(parsed, dict):
                    parsed = {"findings": str(findings), "citations": [], "confidence": "low", "identified_gaps": []}
            except (json.JSONDecodeError, TypeError) as parse_exc:
                logger.warning(
                    "[TASK:%s] JSON parse failed (%s) — wrapping raw text", task_id, parse_exc
                )
                parsed = {
                    "findings": str(findings or ""),
                    "citations": [],
                    "confidence": "low",
                    "identified_gaps": [],
                }

            parsed.setdefault("domain", domain)
            await event_queue.enqueue_event(
                new_data_artifact_update_event(
                    task_id=task_id,
                    context_id=context_id,
                    name="research_findings",
                    data=parsed,
                    last_chunk=True,
                    artifact_id=uuid.uuid4().hex,
                )
            )
            await event_queue.enqueue_event(
                new_text_status_update_event(
                    task_id,
                    context_id,
                    TaskState.TASK_STATE_COMPLETED,
                    f"[{domain}] Complete | {elapsed:.2f}s",
                )
            )
            await event_publisher.emit(
                thread_id=parent_thread_id,
                run_id=run_id,
                domain=domain,
                event_type="subagent_completed",
                message=f"[{domain}] Finished research in {elapsed:.2f}s (confidence={parsed.get('confidence', 'low')})",
                data={
                    "task_id": task_id,
                    "context_id": context_id,
                    "confidence": parsed.get("confidence", "low"),
                    "citations_count": len(parsed.get("citations") or []),
                    "elapsed_s": round(elapsed, 2),
                },
            )

        except Exception as exc:
            elapsed = time.perf_counter() - t_start
            logger.error(
                "[TASK:%s] Unhandled exception | domain=%s | elapsed=%.2fs | %s: %s\n%s",
                task_id,
                domain,
                elapsed,
                type(exc).__name__,
                exc,
                traceback.format_exc(),
            )
            await event_publisher.emit(
                thread_id=parent_thread_id,
                run_id=run_id,
                domain=domain,
                event_type="error",
                message=f"[{domain}] Sub-agent failed: {type(exc).__name__}",
                data={"task_id": task_id, "error": str(exc)},
            )
            try:
                await event_queue.enqueue_event(
                    new_text_status_update_event(
                        task_id,
                        context_id,
                        TaskState.TASK_STATE_FAILED,
                        json.dumps(
                            {
                                "error": type(exc).__name__,
                                "message": str(exc),
                                "domain": domain,
                                "elapsed_s": round(elapsed, 2),
                            }
                        ),
                    )
                )
            except Exception as eq_exc:
                logger.error("[TASK:%s] Failed to enqueue error event: %s", task_id, eq_exc)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or "unknown"
        context_id = context.context_id or "unknown"
        logger.warning("[TASK:%s] Cancel requested", task_id)
        await event_queue.enqueue_event(
            new_text_status_update_event(
                task_id,
                context_id,
                TaskState.TASK_STATE_CANCELED,
                "Research task canceled",
            )
        )
