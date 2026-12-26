from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.events import event_bus
from src.research.agent import close_agent
from src.research.checkpointer import close_checkpointer
from src.research.controller import router as research_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await event_bus.start()
    yield
    await close_agent()
    await close_checkpointer()
    await event_bus.stop()


app = FastAPI(lifespan=lifespan)

app.include_router(research_router)


@app.get("/")
def root():
    return {"message": "Hello from deep-research-engine!"}


@app.get("/health")
def health():
    return {"status": "ok"}


def run_server() -> None:
    """Run the orchestrator server with a psycopg-compatible event loop on Windows."""
    import asyncio
    import selectors
    import sys

    import uvicorn

    if sys.platform == "win32":
        config = uvicorn.Config(app, host="0.0.0.0", port=8000, reload=False, loop="none")
        server = uvicorn.Server(config)
        asyncio.run(
            server.serve(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run_server()


