from contextlib import asynccontextmanager

from fastapi import FastAPI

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
    yield
    await close_agent()
    await close_checkpointer()
    await event_publisher.stop()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def root():
    return {"message": "Hello from a2a-server!"}


@app.get("/health")
def health():
    return {"status": "ok"}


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
