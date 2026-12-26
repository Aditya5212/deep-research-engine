import os
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.core.events import event_bus
from src.core.schemas import schema_registry
from src.core.policy import (
    DEFAULT_AUTONOMY_LEVEL,
    DEFAULT_MAX_TOOL_CALLS,
    list_autonomy_options,
)
from src.research.service import (
    TransientAPIError,
    chat_with_agent,
    ensure_session_title,
    get_pending_interrupts,
    get_thread_history,
    get_thread_state,
    list_sessions,
    resume_agent,
)

router = APIRouter(prefix="/research", tags=["research"])


# ---------------------------------------------------------------------------
# Shared DTOs
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"
    autonomy_level: Literal["supervised", "balanced", "autonomous"] = DEFAULT_AUTONOMY_LEVEL.value
    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, ge=1, le=50)
    include_tavily: bool = True


class ActionRequest(BaseModel):
    """A single tool call awaiting human review."""
    name: str
    args: dict[str, Any]
    description: str | None = None


class ReviewConfig(BaseModel):
    """Describes which decisions are allowed for this tool call."""
    action_name: str
    allowed_decisions: list[Literal["approve", "edit", "reject"]]


class HITLRequestValue(BaseModel):
    """The structured payload inside each interrupt's ``value`` field."""
    action_requests: list[ActionRequest]
    review_configs: list[ReviewConfig]


class InterruptValue(BaseModel):
    """A single pending HITL interrupt (from orchestrator or a domain sub-agent)."""
    id: str
    value: HITLRequestValue
    source: str = "orchestrator"
    context_id: str | None = None
    task_id: str | None = None


class RunMetadata(BaseModel):
    """Execution metadata collected from the agent run via LangChain callbacks."""
    usage: dict[str, Any] = {}
    llm_calls: int = 0
    tool_calls: list[dict[str, Any]] = []
    elapsed_s: float = 0.0


class ChatResponse(BaseModel):
    reply: str | None = None
    thread_id: str
    run_id: str | None = None
    interrupted: bool = False
    interrupts: list[InterruptValue] = []
    metadata: RunMetadata = RunMetadata()


# ---------------------------------------------------------------------------
# Decision models for HITL resume
# ---------------------------------------------------------------------------

class ApproveDecision(BaseModel):
    type: Literal["approve"] = "approve"


class EditedAction(BaseModel):
    name: str
    args: dict[str, Any]


class EditDecision(BaseModel):
    type: Literal["edit"] = "edit"
    edited_action: EditedAction


class RejectDecision(BaseModel):
    type: Literal["reject"] = "reject"
    message: str | None = None


class ResumeRequest(BaseModel):
    """Human decisions for all pending action_requests in the current interrupt."""
    decisions: list[ApproveDecision | EditDecision | RejectDecision]
    context_id: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/policy")
async def research_policy() -> dict[str, Any]:
    """Return available autonomy levels, defaults, and Kafka stream/DLQ/idempotency status."""
    return {
        "default_autonomy_level": DEFAULT_AUTONOMY_LEVEL.value,
        "default_max_tool_calls": DEFAULT_MAX_TOOL_CALLS,
        "autonomy_levels": list_autonomy_options(),
        "kafka_connected": event_bus.kafka_connected,
        "kafka_topic": event_bus.topic,
        "kafka_consumer_group": event_bus.consumer_group,
        "kafka_dlq_topic": event_bus.dlq_topic,
        "kafka_dlq_count": event_bus.dlq_count,
        "kafka_dlq_total": event_bus.dlq_total,
        "idempotency": event_bus.idempotency_stats(),
        "schemas": schema_registry.summary(),
    }


@router.get("/schemas")
async def list_schemas() -> dict[str, Any]:
    """Export all versioned Kafka event JSON Schemas from the embedded registry."""
    return schema_registry.export_manifest()


@router.get("/schemas/{subject}")
async def get_subject_schemas(subject: str) -> dict[str, Any]:
    """List all registered versions and JSON Schemas for a specific event subject."""
    versions = schema_registry.list_versions(subject)
    if not versions:
        raise HTTPException(status_code=404, detail=f"Unknown schema subject: {subject}")
    return {
        "subject": subject,
        "latest_version": versions[-1],
        "versions": [
            schema_registry.get(subject, v).model_dump()  # type: ignore[union-attr]
            for v in versions
        ],
    }


@router.get("/schemas/{subject}/{version}")
async def get_schema_version(subject: str, version: str) -> dict[str, Any]:
    """Return the exact JSON Schema contract for a subject and version."""
    reg = schema_registry.get(subject, version)
    if reg is None:
        raise HTTPException(
            status_code=404,
            detail=f"Schema not found for subject={subject!r}, version={version!r}",
        )
    return reg.model_dump()


@router.get("/dlq")
async def research_dlq(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    """Inspect recent dead-lettered Kafka events captured by the orchestrator."""
    return {
        "dlq_topic": event_bus.dlq_topic,
        "count": event_bus.dlq_count,
        "total": event_bus.dlq_total,
        "events": [ev.model_dump() for ev in event_bus.get_dlq_events(limit=limit)],
    }


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message to the orchestrator agent (MCP tools live on sub-agents only)."""
    try:
        result = await chat_with_agent(
            message=request.message,
            thread_id=request.thread_id,
            autonomy_level=request.autonomy_level,
            max_tool_calls=request.max_tool_calls,
            include_tavily=request.include_tavily,
        )
    except TransientAPIError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"The AI model is temporarily unavailable. Please try again in a moment. ({exc})",
        ) from exc
    return ChatResponse(
        reply=result["reply"],
        thread_id=request.thread_id,
        run_id=result.get("run_id"),
        interrupted=result["interrupted"],
        interrupts=[InterruptValue(**i) for i in result["interrupts"]],
        metadata=RunMetadata(**result.get("metadata", {})),
    )


@router.get("/sessions")
async def sessions(limit: int = 30) -> dict[str, Any]:
    """List saved research sessions from Postgres ordered by latest activity."""
    return {"sessions": await list_sessions(limit=limit)}


@router.post("/session/{thread_id}/title")
async def session_title(thread_id: str) -> dict[str, str]:
    """Generate and persist an LLM title for an existing session based on its first prompt."""
    state = await get_thread_state(thread_id)
    msgs = (state.get("values") or {}).get("messages") or []
    first_prompt = ""
    for m in msgs:
        if m.get("type") == "human":
            content = m.get("content", "")
            first_prompt = content if isinstance(content, str) else str(content)
            break
    if not first_prompt:
        raise HTTPException(status_code=404, detail="No human prompt found for session")
    title = await ensure_session_title(thread_id, first_prompt)
    return {"thread_id": thread_id, "title": title}


@router.get("/session/{thread_id}/events")
async def session_events(thread_id: str, limit: int = 50) -> list[dict[str, Any]]:
    """Return recent structured progress events for a session (polling fallback)."""
    return [ev.model_dump() for ev in event_bus.get_recent(thread_id, limit=limit)]


@router.get("/session/{thread_id}/stream")
async def session_stream(thread_id: str, replay: bool = True) -> StreamingResponse:
    """Stream live research events for a session via Server-Sent Events (Kafka-backed)."""

    async def _event_gen():
        async for ev in event_bus.subscribe(thread_id, replay_recent=replay):
            yield ev.to_sse()

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/session/{thread_id}/interrupts", response_model=list[InterruptValue])
async def session_interrupts(thread_id: str) -> list[InterruptValue]:
    """Get pending orchestrator and sub-agent HITL interrupts without invoking the agent."""
    raw = await get_pending_interrupts(thread_id)
    return [InterruptValue(**i) for i in raw]


@router.post("/session/{thread_id}/resume", response_model=ChatResponse)
async def session_resume(thread_id: str, body: ResumeRequest) -> ChatResponse:
    """Resume an interrupted orchestrator or sub-agent session with human decisions."""
    try:
        result = await resume_agent(
            thread_id=thread_id,
            decisions=[d.model_dump() for d in body.decisions],
            target_context_id=body.context_id,
        )
    except TransientAPIError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"The AI model is temporarily unavailable. Please try again in a moment. ({exc})",
        ) from exc
    return ChatResponse(
        reply=result["reply"],
        thread_id=thread_id,
        run_id=result.get("run_id"),
        interrupted=result["interrupted"],
        interrupts=[InterruptValue(**i) for i in result["interrupts"]],
        metadata=RunMetadata(**result.get("metadata", {})),
    )


@router.get("/session/{thread_id}/state")
async def session_state(thread_id: str, checkpoint_id: str | None = None):
    """Get the current (or a specific checkpoint) state snapshot for a session/thread."""
    return await get_thread_state(thread_id, checkpoint_id)


@router.get("/session/{thread_id}/history")
async def session_history(thread_id: str):
    """Get the full state history (all checkpoints) for a session/thread."""
    return await get_thread_history(thread_id)


# ---------------------------------------------------------------------------
# Sub-agent MCP plugin management proxy (keeps MCP strictly on A2A sub-agents)
# ---------------------------------------------------------------------------

def _a2a_base_url() -> str:
    agent_url = os.getenv("AGENT_URL", "http://localhost:8002/agent/").rstrip("/")
    return agent_url.removesuffix("/agent")


class CustomPluginRequest(BaseModel):
    id: str
    name: str
    url: str
    description: str = ""
    domains: list[str] = Field(default_factory=lambda: ["general"])
    auto_connect: bool = True


async def _proxy_a2a(method: str, path: str, json_body: dict[str, Any] | None = None) -> Any:
    url = f"{_a2a_base_url()}{path}"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(method, url, json=json_body)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code, detail=exc.response.text) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"A2A server unreachable: {exc}") from exc


@router.get("/plugins")
async def list_plugins() -> dict[str, Any]:
    """List MCP knowledge plugins registered on the A2A sub-agent server."""
    return await _proxy_a2a("GET", "/plugins")


@router.post("/plugins/{plugin_id}/connect")
async def connect_plugin(plugin_id: str) -> dict[str, Any]:
    """Connect an MCP plugin on the A2A sub-agent server."""
    return await _proxy_a2a("POST", f"/plugins/{plugin_id}/connect")


@router.post("/plugins/{plugin_id}/disconnect")
async def disconnect_plugin(plugin_id: str) -> dict[str, Any]:
    """Disconnect an MCP plugin on the A2A sub-agent server."""
    return await _proxy_a2a("POST", f"/plugins/{plugin_id}/disconnect")


@router.post("/plugins/custom")
async def register_custom_plugin(body: CustomPluginRequest) -> dict[str, Any]:
    """Register (and optionally connect) a custom HTTP MCP server plugin on the A2A server."""
    return await _proxy_a2a("POST", "/plugins/custom", json_body=body.model_dump())


@router.delete("/plugins/{plugin_id}")
async def remove_custom_plugin(plugin_id: str) -> dict[str, Any]:
    """Disconnect and remove a custom MCP plugin."""
    return await _proxy_a2a("DELETE", f"/plugins/{plugin_id}")
