# Streamlit UI

Minimal pure-Python UI in an isolated `ui/` folder. It communicates with the
FastAPI orchestrator exclusively over HTTP (`ui/client.py`) and has no imports
from backend packages.

## Run

Make sure Postgres, `mcp-server` (`:8001`), `a2a-server` (`:8002`), and the main
orchestrator (`:8000`) are running, then:

```bash
uv run --extra ui streamlit run ui/app.py
```

Override the backend URL if needed:

```bash
ORCHESTRATOR_URL=http://localhost:8000 uv run --extra ui streamlit run ui/app.py
```
