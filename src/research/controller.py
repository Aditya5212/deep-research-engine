from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.core.events import event_bus
from src.core.policy import (
    DEFAULT_AUTONOMY_LEVEL,
    DEFAULT_MAX_TOOL_CALLS,
    list_autonomy_options,
)
from src.research.service import (
    TransientAPIError,
    chat_with_agent,
    get_pending_interrupts,
    get_thread_history,
    get_thread_state,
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
    """Return available autonomy levels, defaults, and Kafka stream status."""
    return {
        "default_autonomy_level": DEFAULT_AUTONOMY_LEVEL.value,
        "default_max_tool_calls": DEFAULT_MAX_TOOL_CALLS,
        "autonomy_levels": list_autonomy_options(),
        "kafka_connected": event_bus.kafka_connected,
        "kafka_topic": event_bus.topic,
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
