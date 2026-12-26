import json
import os
import traceback
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import get_data_parts, new_text_part
from a2a.types import Message, Role, SendMessageRequest, TaskState
from google.protobuf.struct_pb2 import Struct
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel

from src.app_logger import get_logger
from src.core.events import EventType, ResearchEvent, event_bus
from src.core.policy import DEFAULT_AUTONOMY_LEVEL, DEFAULT_MAX_TOOL_CALLS
from src.research.state import ResearchAgentState

logger = get_logger("research.delegate_tool")


class DelegateResearchInput(BaseModel):
    sub_question: str
    domain: str  # finance | medical | tech | legal | general
    context_id: str | None = None  # None = fresh thread; existing id = continue that thread


RESEARCH_AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8002/agent/")


def _tool_command(
    tool_call_id: str,
    result_payload: dict[str, Any],
    state_update: dict[str, Any] | None = None,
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


async def invoke_a2a_subagent(
    *,
    sub_question: str,
    domain: str,
    context_id: str,
    parent_thread_id: str = "",
    run_id: str = "",
    autonomy_level: str = DEFAULT_AUTONOMY_LEVEL.value,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    include_tavily: bool = True,
    resume_decisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Send or resume a task on the remote A2A domain research agent."""
    async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as httpx_client:
        client = await create_client(
            agent=RESEARCH_AGENT_URL,
            client_config=ClientConfig(httpx_client=httpx_client),
        )

        message = Message(
            role=Role.ROLE_USER,
            message_id=uuid.uuid4().hex,
            context_id=context_id,
            parts=[new_text_part(sub_question or "Resume pending research task.")],
        )
        metadata_payload: dict[str, Any] = {
            "domain": domain,
            "parent_thread_id": parent_thread_id,
            "run_id": run_id,
            "autonomy_level": autonomy_level,
            "max_tool_calls": max_tool_calls,
            "include_tavily": include_tavily,
        }
        if resume_decisions is not None:
            metadata_payload["resume_decisions"] = resume_decisions

        request_metadata = Struct()
        request_metadata.update(metadata_payload)
        request = SendMessageRequest(
            message=message,
            metadata=request_metadata,
        )

        returned_task_id = ""
        artifacts: list[dict[str, Any]] = []
        input_required = False

        async for event in client.send_message(request):
            payload_type = event.WhichOneof("payload")
            if payload_type == "task":
                if event.task.id:
                    returned_task_id = event.task.id
                if event.task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
                    input_required = True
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
                if event.status_update.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
                    input_required = True

    merged = artifacts[-1] if artifacts else {}
    task_key = returned_task_id or uuid.uuid4().hex

    if input_required or merged.get("status") == "input_required":
        return {
            "status": "input_required",
            "domain": domain,
            "context_id": context_id,
            "task_id": task_key,
            "interrupts": merged.get("interrupts", []),
        }

    return {
        "status": "completed",
        "findings": merged.get("findings", ""),
        "citations": merged.get("citations", []),
        "confidence": merged.get("confidence", "low"),
        "identified_gaps": merged.get("identified_gaps", []),
        "domain": domain,
        "context_id": context_id,
        "task_id": task_key,
    }


@tool("delegate_research_task", args_schema=DelegateResearchInput, return_direct=False)
async def delegate_research_task(
    sub_question: str,
    domain: str,
    state: Annotated[ResearchAgentState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    config: RunnableConfig,
    context_id: str | None = None,
) -> Command:
    """
    Delegate a sub-question to a domain research A2A sub-agent.

    Pass context_id=None to spawn a fresh isolated agent thread, or pass an
    existing context_id from list_delegated_tasks to continue researching with
    prior memory.

    Note: The orchestrator has no direct MCP tools — all arXiv, GitHub,
    SEC EDGAR, and optional Tavily lookups happen inside domain sub-agents.
    """
    resolved_context_id = context_id or uuid.uuid4().hex
    is_new = context_id is None
    parent_thread_id = (config.get("configurable") or {}).get("thread_id", "")
    run_id = state.get("run_id") or ""
    autonomy_level = state.get("autonomy_level") or DEFAULT_AUTONOMY_LEVEL.value
    max_tool_calls = int(state.get("max_tool_calls") or DEFAULT_MAX_TOOL_CALLS)
    include_tavily = state.get("include_tavily", True)

    logger.info(
        "[DELEGATE] domain=%s | context_id=%s | new=%s | autonomy=%s | budget=%d | q=%r",
        domain,
        resolved_context_id,
        is_new,
        autonomy_level,
        max_tool_calls,
        sub_question,
    )
    if parent_thread_id:
        await event_bus.publish(
            ResearchEvent(
                thread_id=parent_thread_id,
                run_id=run_id,
                source="orchestrator",
                event_type=EventType.DELEGATION_STARTED,
                message=f"Delegating [{domain}] sub-question: {sub_question}",
                data={
                    "domain": domain,
                    "context_id": resolved_context_id,
                    "new_thread": is_new,
                    "autonomy_level": autonomy_level,
                    "max_tool_calls": max_tool_calls,
                    "include_tavily": include_tavily,
                },
            )
        )

    try:
        response = await invoke_a2a_subagent(
            sub_question=sub_question,
            domain=domain,
            context_id=resolved_context_id,
            parent_thread_id=parent_thread_id,
            run_id=run_id,
            autonomy_level=autonomy_level,
            max_tool_calls=max_tool_calls,
            include_tavily=include_tavily,
        )
    except Exception as exc:
        logger.error(
            "[DELEGATE] A2A call failed | domain=%s | %s: %s\n%s",
            domain,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        return _tool_command(
            tool_call_id,
            {
                "status": "error",
                "error": type(exc).__name__,
                "message": f"A2A agent error: {exc}",
                "findings": "",
                "citations": [],
                "confidence": "low",
                "identified_gaps": [f"Agent error: {exc}"],
                "context_id": resolved_context_id,
                "task_id": "",
            },
        )

    task_key = response["task_id"]
    if response.get("status") == "input_required":
        # Persist sub-agent interrupt so the orchestrator service surfaces it to the user.
        state_update = {
            "delegated_tasks": {
                task_key: {
                    "sub_question": sub_question,
                    "domain": domain,
                    "context_id": resolved_context_id,
                    "status": "input_required",
                    "confidence": "pending",
                    "delegated_at": datetime.now(UTC).isoformat(),
                }
            },
            "pending_subagent_interrupts": {
                resolved_context_id: {
                    "source": f"subagent:{domain}",
                    "domain": domain,
                    "context_id": resolved_context_id,
                    "task_id": task_key,
                    "sub_question": sub_question,
                    "interrupts": response.get("interrupts", []),
                }
            },
        }
        return _tool_command(
            tool_call_id,
            {
                "status": "input_required",
                "message": (
                    f"The [{domain}] sub-agent paused awaiting human approval. "
                    "Do NOT retry or bypass this task — stop and wait for the user's decision."
                ),
                "context_id": resolved_context_id,
                "task_id": task_key,
                "interrupts": response.get("interrupts", []),
            },
            state_update,
        )

    state_update = {
        "delegated_tasks": {
            task_key: {
                "sub_question": sub_question,
                "domain": domain,
                "context_id": resolved_context_id,
                "status": "completed",
                "confidence": response.get("confidence", "low"),
                "delegated_at": datetime.now(UTC).isoformat(),
            }
        },
        "pending_subagent_interrupts": {resolved_context_id: None},
    }
    return _tool_command(tool_call_id, response, state_update)
