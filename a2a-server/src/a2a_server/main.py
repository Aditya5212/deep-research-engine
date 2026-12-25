from contextlib import asynccontextmanager

from fastapi import FastAPI

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCard, AgentCapabilities, AgentSkill

from a2a_server.agent import close_agent
from a2a_server.agent_executor import ResearchAgentExecutor
from a2a_server.checkpointer import close_checkpointer
from a2a_server.config import settings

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
    url=settings.agent_url,
    version="1.0.0",
    default_input_modes=["text"],
    default_output_modes=["text", "data"],
    capabilities=AgentCapabilities(streaming=True),
    skills=[research_skill],
)

handler = DefaultRequestHandler(
    agent_executor=ResearchAgentExecutor(),
    task_store=InMemoryTaskStore(),
)

a2a_app = A2AStarletteApplication(
    agent_card=agent_card,
    http_handler=handler,
).build()


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with a2a_app.router.lifespan_context(app):
        yield
        await close_agent()
        await close_checkpointer()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def root():
    return {"message": "Hello from a2a-server!"}


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/agent", a2a_app)


def run_server() -> None:
    """Entry point for `uv run a2a-start`."""
    import uvicorn

    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run_server()
