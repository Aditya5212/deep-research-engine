import json
import time
import traceback
import uuid

from a2a.helpers.proto_helpers import (
    MessageToDict,
    new_data_artifact_update_event,
    new_task,
    new_text_status_update_event,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import TaskState

from a2a_server.agent import researcher_agent_context
from a2a_server.app_logger import get_logger

logger = get_logger("a2a.executor")


def _extract_metadata(raw_metadata) -> dict:
    """Normalize A2A 1.0 protobuf Struct or dict metadata to a plain dict."""
    if raw_metadata is None:
        return {}
    if isinstance(raw_metadata, dict):
        return raw_metadata
    return MessageToDict(raw_metadata)


class ResearchAgentExecutor(AgentExecutor):
    """
    A2A AgentExecutor for a deep research domain agent.
    Delegates all agent logic to agent.py — no agent is built here.
    """

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or str(uuid.uuid4())
        context_id = context.context_id or str(uuid.uuid4())
        user_message = context.get_user_input()
        metadata = _extract_metadata(context.metadata)
        domain = metadata.get("domain", "general")
        sub_question = user_message

        logger.info(
            "[TASK:%s] >>> Execute called | domain=%s | question=%r",
            task_id, domain, sub_question,
        )

        # ── Enqueue: initial Task (required in A2A 1.0 before status/artifact events) ──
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

        # ── Enqueue: task started ──────────────────────────────────────────────
        logger.debug("[TASK:%s] Enqueuing TASK_STATE_WORKING (started)", task_id)
        await event_queue.enqueue_event(
            new_text_status_update_event(
                task_id,
                context_id,
                TaskState.TASK_STATE_WORKING,
                f"[{domain}] Starting research: '{sub_question}'",
            )
        )

        findings = None
        t_start = time.perf_counter()

        # ── Agent: non-streaming ainvoke (JSON-RPC, message/send) ─────────────
        # Streaming is intentionally disabled here. The agent runs to completion
        # and returns a single structured response artifact.

        try:
            logger.info("[TASK:%s] Opening researcher_agent_context domain=%s", task_id, domain)
            async with researcher_agent_context(domain=domain) as agent:
                logger.debug("[TASK:%s] Agent ready — calling ainvoke", task_id)
                result = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": sub_question}]},
                    config={
                        "configurable": {
                            # thread_id scopes the checkpoint to this conversation context.
                            # Using context_id groups all turns in the same session;
                            # use task_id here instead if you want per-task isolation.
                            "thread_id": context_id,
                        }
                    },
                )
                # Extract final AI message content from the returned state
                messages = result.get("messages", [])
                for msg in reversed(messages):
                    if getattr(msg, "content", None) and not getattr(msg, "tool_calls", None):
                        findings = msg.content
                        break

            elapsed = time.perf_counter() - t_start
            logger.info(
                "[TASK:%s] ainvoke complete | elapsed=%.2fs | findings=%s",
                task_id, elapsed, findings is not None,
            )

            # ── Parse findings ─────────────────────────────────────────────────
            try:
                parsed = json.loads(findings) if isinstance(findings, str) else {}
                logger.debug("[TASK:%s] Parsed findings as JSON successfully", task_id)
            except (json.JSONDecodeError, TypeError) as parse_exc:
                logger.warning(
                    "[TASK:%s] JSON parse failed (%s) — using raw string", task_id, parse_exc
                )
                parsed = {
                    "findings": str(findings),
                    "citations": [],
                    "confidence": "low",
                    "identified_gaps": [],
                }

            # ── Enqueue: artifact (final structured result) ────────────────────
            artifact_id = uuid.uuid4().hex
            logger.info("[TASK:%s] Enqueuing TaskArtifactUpdateEvent (artifact_id=%s)", task_id, artifact_id)
            await event_queue.enqueue_event(
                new_data_artifact_update_event(
                    task_id=task_id,
                    context_id=context_id,
                    name="research_findings",
                    data=parsed,
                    last_chunk=True,
                    artifact_id=artifact_id,
                )
            )

            # ── Enqueue: completed ─────────────────────────────────────────────
            logger.info("[TASK:%s] Enqueuing TASK_STATE_COMPLETED", task_id)
            await event_queue.enqueue_event(
                new_text_status_update_event(
                    task_id,
                    context_id,
                    TaskState.TASK_STATE_COMPLETED,
                    f"[{domain}] Complete | {elapsed:.2f}s",
                )
            )
            logger.info("[TASK:%s] <<< Execute finished", task_id)

        except Exception as exc:
            elapsed = time.perf_counter() - t_start
            logger.error(
                "[TASK:%s] Unhandled exception | domain=%s | elapsed=%.2fs | %s: %s\n%s",
                task_id, domain, elapsed,
                type(exc).__name__, exc,
                traceback.format_exc(),
            )
            try:
                await event_queue.enqueue_event(
                    new_text_status_update_event(
                        task_id,
                        context_id,
                        TaskState.TASK_STATE_FAILED,
                        json.dumps({
                            "error": type(exc).__name__,
                            "message": str(exc),
                            "domain": domain,
                            "elapsed_s": round(elapsed, 2),
                        }),
                    )
                )
            except Exception as eq_exc:
                logger.error(
                    "[TASK:%s] Failed to enqueue error event: %s", task_id, eq_exc
                )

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
        logger.info("[TASK:%s] Enqueued TASK_STATE_CANCELED", task_id)
