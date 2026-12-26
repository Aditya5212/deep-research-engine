# Deep Research Engine

Multi-service research system built around **three servers**:

1. **MCP Server** — Tavily tools exposed over Streamable HTTP
2. **A2A Server** — remote domain research agent (cloud-ready)
3. **Main Orchestrator** — FastAPI app that handles user queries, HITL, and delegates work

---

## Architecture

```
User / Streamlit UI (:8501)
  │  POST /chat, /resume   ▲  SSE /stream
  ▼                        │
Main Orchestrator (FastAPI, :8000) ──► Apache Kafka (:9092, topic: research.events)
  │  Plans · Autonomy · Dual HITL · Synthesizes        ▲
  │  (NO direct MCP tools)                             │
  └── delegate_research_task (A2A 1.0)                 │
         ▼                                             │
      A2A Sub-Agent Server (:8002) ────────────────────┘
         └── Domain routing + ToolBudget + HITL
         └── MCP Streamable HTTP ──► MCP Server (FastMCP 4, :8001/mcp)
```

> **Checkpoint 5 (Kafka Resiliency):** Event streaming on `research.events` now includes a **Dead Letter Queue** (`research.events.dlq`), **Postgres-backed idempotent consumers** (`processed_events`), and an embedded **versioned Schema Registry** (`GET /research/schemas`). Start learning in [docs/architecture.md](docs/architecture.md) and try the hands-on exercises in [docs/labs.md](docs/labs.md). See [AGENTS.md](AGENTS.md) for invariants and [ROADMAP.md](ROADMAP.md) for the 3-phase plan.

## Why this architecture

- **Isolation**: MCP and A2A run in their own processes with separate deps and configs.
- **Scalability**: A2A can scale independently for heavy research workloads.
- **Cost control**: MCP traffic is centralized and observable; A2A can be throttled.
- **Failure containment**: MCP outages do not crash the orchestrator; failures are localized.
- **Deployment flexibility**: A2A can run on remote/cloud hosts, MCP can run close to Tavily.
- **Faster iteration**: Each service can be updated/redeployed without restarting the whole system.

### Server responsibilities

**1) MCP Server (mcp-server)**
- Standalone Tavily MCP server
- Exposes tools over Streamable HTTP
- Runs on `http://localhost:8001/mcp`

**2) A2A Server (a2a-server)**
- Hosts the domain researcher agent
- Uses MCP tools over HTTP (`MCP_SERVER_URL`)
- Exposes A2A endpoint at `/agent`
- Intended to run as a separate service in cloud or on another machine

**3) Main Orchestrator (root main.py)**
- FastAPI app for `/research/*` endpoints, autonomy policy, and unified dual HITL flows
- Delegates sub-questions to A2A via `AGENT_URL` (no direct MCP tools — MCP is sub-agent-only)
- Consumes `research.events` with DLQ, Postgres idempotency, and schema validation

---

## Requirements

- Python ≥ 3.12
- [uv](https://docs.astral.sh/uv/) package manager
- Docker (for Postgres via `docker compose`)

---

## Setup

### 1) Main orchestrator
```bash
uv sync
cp .env.example .env
```

Set in `.env`:
```
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=deep_research
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

AGENT_URL=http://localhost:8002/agent/
MCP_SERVER_URL=http://localhost:8001/mcp
```

### 2) MCP server
```bash
cd mcp-server
cp .env.example .env
uv sync
```

### 3) A2A server
```bash
cd a2a-server
cp .env.example .env
uv sync
```

---

## Running the stack (local)

### Quick start (all 4 services in one command)
```bash
# Start Postgres + Kafka + Kafka UI, then MCP (:8001), A2A (:8002), Orchestrator (:8000), and Streamlit UI (:8501)
uv run --extra ui python start_all.py --with-docker

# Or if Docker Compose is already running:
uv run --extra ui python start_all.py

# Backend only (skip Streamlit UI):
uv run python start_all.py --no-ui
```

### Manual startup (per service)

#### Start Postgres & Kafka
```bash
docker compose up -d
```

### Start MCP server
```bash
cd mcp-server
uv run mcp-start
```

### Start main orchestrator
```bash
cd ..
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
# On Windows without --reload (so psycopg async uses SelectorEventLoop):
uv run python main.py
```

### A2A server
Start the A2A server separately (recommended and now required):

```bash
cd a2a-server
uv run a2a-start
```

The A2A endpoint will be available at:

```
http://localhost:8002/agent
```

Make sure `AGENT_URL` in `.env` points to that URL.

---

## MCP Knowledge Plugins (Read-Only)

`mcp-server/` mounts each provider as an independent Streamable HTTP plugin so
users can **connect and disconnect** plugins live from the Streamlit UI (or via
`/research/plugins/*`) without restarting:

| Plugin | Endpoint | Cost / Key | Tools |
|---|---|---|---|
| **arXiv** | `/arxiv/mcp` | Free, no key | `arxiv_search`, `arxiv_get_paper` |
| **GitHub** | `/github/mcp` | Free (optional `GITHUB_TOKEN`) | `github_search_repos`, `github_get_readme`, `github_search_code` |
| **SEC EDGAR** | `/sec/mcp` | Free (`SEC_USER_AGENT`) | `sec_search_companies`, `sec_get_filings`, `sec_get_company_facts` |
| **PyPI & npm** | `/packages/mcp` | Free, no key | `pypi_get_package`, `npm_get_package`, `npm_search_packages` |
| **Hacker News** | `/hn/mcp` | Free, no key | `hn_search_stories`, `hn_get_comments` |
| **OSV / CVE** | `/osv/mcp` | Free, no key | `osv_check_package`, `osv_get_vulnerability` |
| **Tavily** | `/tavily/mcp` | Paid (`TAVILY_API_KEY`) | `tavily_search`, `tavily_extract`, `tavily_crawl`, `tavily_map`, `tavily_research` |

The legacy unified endpoint remains available at `http://localhost:8001/mcp`.
See the Tavily parameter reference in [mcp-server/README.md](mcp-server/README.md).

---

## API endpoints (main orchestrator)

- `GET /` — welcome message
- `GET /health` — health check
- `GET /research/policy` — autonomy levels, defaults, and Kafka stream/DLQ/idempotency/schema status
- `GET /research/dlq` — inspect recent dead-lettered Kafka events (`research.events.dlq`)
- `GET /research/schemas` — export versioned Kafka event JSON Schemas and fingerprints
- `POST /research/chat` — main chat endpoint (`autonomy_level`, `max_tool_calls`, `include_tavily`)
- `GET /research/session/{thread_id}/stream` — live SSE event stream (Kafka-backed with in-memory fallback)
- `GET /research/session/{thread_id}/events` — recent structured progress events (polling)
- `GET /research/sessions` — list saved previous sessions from Postgres (with LLM-generated titles)
- `POST /research/session/{thread_id}/title` — generate and save a concise LLM title for a session
- `GET /research/plugins` / `POST /research/plugins/{id}/{connect,disconnect}` — runtime MCP plugin toggles
- `GET /research/session/{thread_id}/interrupts` — pending orchestrator + sub-agent HITL interrupts
- `POST /research/session/{thread_id}/resume` — unified HITL resume (orchestrator or sub-agent)
- `GET /research/session/{thread_id}/state` — state snapshot
- `GET /research/session/{thread_id}/history` — state history

Full API docs at `http://localhost:8000/docs`.

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — Annotated multi-agent blueprint with Mermaid diagrams (MCP, A2A 1.0, Kafka resiliency, two-tier HITL)
- [docs/labs.md](docs/labs.md) — Four runnable hands-on labs (0-credit due diligence, `supervised` HITL, Kafka DLQ/idempotency/schemas, custom MCP plugin)
- [evals/README.md](evals/README.md) — Zero-credit reliability, policy, citation, and cost evaluation harness (`python -m evals.runner`)
- [ROADMAP.md](ROADMAP.md) — Three-phase product & open-source blueprint roadmap
- [AGENTS.md](AGENTS.md) — Architecture invariants and checkpoint log

## Project structure

```
deep-research-engine/
├── main.py                    # Orchestrator FastAPI app
├── src/
│   └── research/               # Orchestrator agent + HITL + delegation
│       ├── agent.py
│       ├── delegate_tool.py
│       ├── controller.py
│       └── service.py
├── a2a-server/                 # Remote domain research agent (A2A)
├── mcp-server/                 # Standalone Tavily MCP server
├── pyproject.toml
├── docker-compose.yml
└── .env.example
```

---

## License

MIT
