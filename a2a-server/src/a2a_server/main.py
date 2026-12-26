from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils.constants import PROTOCOL_VERSION_1_0

from a2a_server.agent import close_agent
from a2a_server.agent_executor import ResearchAgentExecutor
from a2a_server.checkpointer import close_checkpointer
from a2a_server.config import settings
from a2a_server.events import event_publisher
from a2a_server.plugins import plugin_manager

# --- A2A Agent Card ---
research_skill = AgentSkill(
    id="deep_research",
    name="Deep Domain Research",
    description="Researches a sub-question with iterative search and structured findings.",
    tags=["research", "search", "analysis"],
    examples=["What are latest EU AI regulations?"],
    input_modes=["text"],
    output_modes=["text", "data"],
)

agent_card = AgentCard(
    name="Deep Research Domain Agent",
    description="Domain-aware deep research agent with streaming.",
    supported_interfaces=[
        AgentInterface(
            url=settings.agent_url,
            protocol_binding="JSONRPC",
            protocol_version=PROTOCOL_VERSION_1_0,
        )
    ],
    version="1.0.0",
    default_input_modes=["text"],
    default_output_modes=["text", "data"],
    capabilities=AgentCapabilities(streaming=True),
    skills=[research_skill],
)

handler = DefaultRequestHandler(
    agent_executor=ResearchAgentExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=agent_card,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await event_publisher.start()
    await plugin_manager.initialize()
    yield
    await close_agent()
    await close_checkpointer()
    await event_publisher.stop()


app = FastAPI(lifespan=lifespan)


class CustomPluginRequest(BaseModel):
    id: str
    name: str
    url: str
    description: str = ""
    domains: list[str] = Field(default_factory=lambda: ["general"])
    auto_connect: bool = True


@app.get("/plugins")
async def list_plugins():
    return {"plugins": await plugin_manager.list_plugins()}


@app.post("/plugins/{plugin_id}/connect")
async def connect_plugin(plugin_id: str):
    try:
        return await plugin_manager.connect(plugin_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/plugins/{plugin_id}/disconnect")
async def disconnect_plugin(plugin_id: str):
    try:
        return await plugin_manager.disconnect(plugin_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/plugins/custom")
async def register_custom_plugin(body: CustomPluginRequest):
    try:
        return await plugin_manager.register_custom(
            plugin_id=body.id,
            name=body.name,
            url=body.url,
            description=body.description,
            domains=body.domains,
            auto_connect=body.auto_connect,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/plugins/{plugin_id}")
async def delete_custom_plugin(plugin_id: str):
    try:
        return await plugin_manager.remove_custom(plugin_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/")
def root():
    return {"message": "Hello from a2a-server!"}


@app.get("/health")
def health():
    from a2a_server.events import SCHEMA_VERSION

    return {
        "status": "ok",
        "event_schema_version": SCHEMA_VERSION,
        "kafka_dlq_topic": event_publisher.dlq_topic,
        "kafka_dlq_count": event_publisher.dlq_count,
        "kafka_dlq_total": event_publisher.dlq_total,
    }


@app.get("/events/dlq")
def events_dlq(limit: int = 50):
    clamped = max(1, min(limit, 200))
    return {
        "dlq_topic": event_publisher.dlq_topic,
        "count": event_publisher.dlq_count,
        "total": event_publisher.dlq_total,
        "events": event_publisher.get_dlq_events(limit=clamped),
    }


add_a2a_routes_to_fastapi(
    app,
    agent_card_routes=create_agent_card_routes(
        agent_card=agent_card,
        card_url="/agent/.well-known/agent-card.json",
    ),
    jsonrpc_routes=create_jsonrpc_routes(
        request_handler=handler,
        rpc_url="/agent/",
    ),
)


def run_server() -> None:
    """Entry point for `uv run a2a-start`."""
    import asyncio
    import selectors
    import sys

    import uvicorn

    if sys.platform == "win32":
        # psycopg async pool requires SelectorEventLoop rather than ProactorEventLoop.
        config = uvicorn.Config(
            app,
            host=settings.host,
            port=settings.port,
            reload=False,
            loop="none",
        )
        server = uvicorn.Server(config)
        asyncio.run(
            server.serve(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            reload=False,
        )


if __name__ == "__main__":
    run_server()
