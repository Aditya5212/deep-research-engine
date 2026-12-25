import json
import os
import traceback
import uuid
from datetime import datetime, UTC
from typing import Annotated

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import get_data_parts, new_text_part
from a2a.types import Message, Role, SendMessageRequest
from google.protobuf.struct_pb2 import Struct
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel

from src.app_logger import get_logger
from src.research.state import ResearchAgentState

logger = get_logger("research.delegate_tool")


class DelegateResearchInput(BaseModel):
    sub_question: str
    domain: str  # finance | medical | tech | legal | general
    context_id: str | None = None  # None = fresh thread; existing id = continue that thread


RESEARCH_AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8002/agent/")


def _tool_command(
    tool_call_id: str,
    result_payload: dict,
    state_update: dict | None = None,
) -> Command:
    """Build a LangGraph Command that updates state and attaches the ToolMessage."""
    update = dict(state_update or {})
    update["messages"] = [
        ToolMessage(
            content=json.dumps(result_payload),
            tool_call_id=tool_call_id,
        )
    ]
    return Command(update=update)


@tool("delegate_research_task", args_schema=DelegateResearchInput, return_direct=False)
async def delegate_research_task(
    sub_question: str,
    domain: str,
    state: Annotated[ResearchAgentState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    context_id: str | None = None,
) -> Command:
    """
    Delegate a sub-question to a domain research A2A sub-agent.

    The orchestrator controls which agent thread handles the request:

    - Pass context_id=None (or omit it) to spawn a FRESH agent thread.
      Use this when researching a new topic that needs its own isolated context.

    - Pass an existing context_id from list_delegated_tasks to CONTINUE that
      agent thread. The sub-agent will have full memory of its prior searches
      and can build on them without re-searching from scratch.

    Always call list_delegated_tasks first to see what threads already exist
    before deciding whether to reuse or create a new one.

    Writes the delegation record into ResearchAgentState.delegated_tasks keyed
    by the A2A task_id. Returns structured findings, citations, confidence,
    and identified_gaps.
    """
    # ── Resolve context_id (= A2A thread_id for the sub-agent) ────────────────
    # None  → orchestrator wants a fresh isolated thread for this sub-question.
    # value → orchestrator chose to continue an existing thread (keeps memory).
    resolved_context_id: str = context_id or uuid.uuid4().hex
    is_new = context_id is None
    logger.info(
        "[DELEGATE] domain=%s | context_id=%s | new_thread=%s | question=%r",
        domain, resolved_context_id, is_new, sub_question,
    )

    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as httpx_client:
            # ── Connect to A2A server ──────────────────────────────────────────
            try:
                client = await create_client(
                    agent=RESEARCH_AGENT_URL,
                    client_config=ClientConfig(httpx_client=httpx_client),
                )
            except Exception as exc:
                logger.error(
                    "[DELEGATE] create_client failed | domain=%s | %s: %s\n%s",
                    domain, type(exc).__name__, exc, traceback.format_exc(),
                )
                return _tool_command(tool_call_id, {
                    "error": type(exc).__name__,
                    "message": f"Failed to connect to A2A research agent: {exc}",
                    "findings": "",
                    "citations": [],
                    "confidence": "low",
                    "identified_gaps": [f"Agent connection error: {exc}"],
                    "context_id": resolved_context_id,
                    "task_id": "",
                })

            message = Message(
                role=Role.ROLE_USER,
                message_id=uuid.uuid4().hex,
                # task_id intentionally omitted — A2A SDK generates a fresh one per request.
                # context_id is the stable thread identifier chosen by the orchestrator.
                context_id=resolved_context_id,
                parts=[new_text_part(sub_question)],
            )
            request_metadata = Struct()
            request_metadata.update({"domain": domain})
            request = SendMessageRequest(
                message=message,
                metadata=request_metadata,
            )

            returned_task_id: str = ""
            artifacts: list[dict] = []

            # ── Stream events from A2A server ──────────────────────────────────
            try:
                async for event in client.send_message(request):
                    payload_type = event.WhichOneof("payload")
                    if payload_type == "task":
                        if event.task.id:
                            returned_task_id = event.task.id
                        for art in event.task.artifacts:
                            artifacts.extend(
                                d for d in get_data_parts(art.parts) if isinstance(d, dict)
                            )
                    elif payload_type == "artifact_update":
                        if event.artifact_update.task_id:
                            returned_task_id = event.artifact_update.task_id
                        artifacts.extend(
                            d
                            for d in get_data_parts(event.artifact_update.artifact.parts)
                            if isinstance(d, dict)
                        )
                    elif payload_type == "status_update":
                        if event.status_update.task_id:
                            returned_task_id = event.status_update.task_id
            except Exception as exc:
                logger.error(
                    "[DELEGATE] send_message failed | domain=%s | context_id=%s | %s: %s\n%s",
                    domain, resolved_context_id, type(exc).__name__, exc, traceback.format_exc(),
                )
                return _tool_command(tool_call_id, {
                    "error": type(exc).__name__,
                    "message": f"A2A agent communication error: {exc}",
                    "findings": "",
                    "citations": [],
                    "confidence": "low",
                    "identified_gaps": [f"Communication error: {exc}"],
                    "context_id": resolved_context_id,
                    "task_id": returned_task_id,
                })

            merged = artifacts[-1] if artifacts else {}
            if not merged:
                logger.warning(
                    "[DELEGATE] No artifacts received | domain=%s | context_id=%s",
                    domain, resolved_context_id,
                )

            task_key = returned_task_id or uuid.uuid4().hex
            result_payload = {
                "findings":        merged.get("findings", ""),
                "citations":       merged.get("citations", []),
                "confidence":      merged.get("confidence", "low"),
                "identified_gaps": merged.get("identified_gaps", []),
                "context_id":      resolved_context_id,
                "task_id":         task_key,
            }

            # ── Persist delegation record into graph state ──────────────────────
            # Command(update=...) is applied atomically by LangGraph's ToolNode
            # along with the ToolMessage — the orchestrator sees the updated
            # delegated_tasks on its very next step.
            state_update = {
                "delegated_tasks": {
                    task_key: {
                        "sub_question":  sub_question,
                        "domain":        domain,
                        "context_id":    resolved_context_id,
                        "confidence":    merged.get("confidence", "low"),
                        "delegated_at":  datetime.now(UTC).isoformat(),
                    }
                }
            }
            logger.info(
                "[DELEGATE] Persisting task | task_id=%s | domain=%s | context_id=%s | confidence=%s",
                task_key, domain, resolved_context_id, merged.get("confidence", "low"),
            )
            return _tool_command(tool_call_id, result_payload, state_update)

    except Exception as exc:
        logger.error(
            "[DELEGATE] Unexpected error | domain=%s | %s: %s\n%s",
            domain, type(exc).__name__, exc, traceback.format_exc(),
        )
        return _tool_command(tool_call_id, {
            "error": type(exc).__name__,
            "message": str(exc),
            "findings": "",
            "citations": [],
            "confidence": "low",
            "identified_gaps": [f"Unexpected error: {exc}"],
            "context_id": resolved_context_id,
            "task_id": "",
        })
