# Deep Research Engine

A runnable, multi-service **multi-agent reference architecture** built around three decoupled Python servers — mirroring how production agentic systems separate **orchestration**, **remote agent execution (A2A 1.0)**, **remote tool hosting (MCP)**, **event streaming (Kafka)**, and **durable state (PostgreSQL)**.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    User["User"]
    UI["Streamlit UI (:8501)<br/>ui/ — HTTP-only client"]
    Orch["Main Orchestrator (:8000)<br/>FastAPI + LangGraph"]
    A2A["A2A Sub-Agent Server (:8002)<br/>a2a-server/"]
    MCP["FastMCP 4 Plugin Server (:8001)<br/>mcp-server/"]
    Kafka["Apache Kafka (:9092)<br/>research.events &amp; research.events.dlq"]
    KafkaUI["Kafka UI (:8080)"]
    PG["PostgreSQL 17 (:5432)<br/>checkpoints · session_titles · processed_events"]

    User --> UI
    UI -->|"POST /research/chat, /resume<br/>GET /research/sessions, /plugins/*"| Orch
    Orch -->|"SSE /stream &amp; polling /events"| UI
    Orch -->|"A2A 1.0 JSON-RPC / SSE<br/>(task dispatch &amp; HITL resume)"| A2A
    A2A -->|"MCP Streamable HTTP<br/>(/arxiv, /github, /sec, /packages, /hn, /osv, /tavily)"| MCP
    Orch <-->|"Produce &amp; consume<br/>(DLQ · idempotency · schema v1.0)"| Kafka
    A2A -->|"Produce sub-agent events"| Kafka
    Kafka -.-> KafkaUI
    Orch <--> PG
    A2A <--> PG
```

### How Data Moves (4 Separate Planes)

| Plane | Protocol / Store | What Flows Through It |
|---|---|---|
| **Control & Task Plane** | A2A 1.0 HTTP/JSON-RPC + SSE (`:8002/agent/`) | Sub-question delegation, `context_id` thread reuse, `TASK_STATE_INPUT_REQUIRED` pause/resume, and final structured findings |
| **Tool & Knowledge Plane** | MCP Streamable HTTP (`:8001/*/mcp`) | Read-only external knowledge search — wired **exclusively** to A2A sub-agents (never directly to the orchestrator) |
| **Event & Observability Plane** | Apache Kafka (`research.events`, `research.events.dlq`) | Real-time progress steps, tool calls, HITL transitions, and errors keyed by `thread_id`, streamed to the UI over SSE with in-memory fallback if Kafka is offline |
| **Durability Plane** | PostgreSQL 17 (`:5432`) | LangGraph conversation checkpoints, LLM-generated `session_titles`, and `processed_events` for atomic idempotent Kafka consumption |

> **Important design note:** Kafka is used for **decoupled event streaming and observability**, not for dispatching tasks or approvals between agents. Task delegation and HITL resumes travel over A2A 1.0 HTTP/JSON-RPC.

### Core Design Choices

- **Sub-agent-only MCP:** The orchestrator plans, delegates via `delegate_research_task`, enforces budgets/autonomy, and synthesizes cited reports — all external MCP tools live on A2A sub-agents.
- **Two-tier HITL & Autonomy Policy:** `supervised` (pause everywhere), `balanced` *(default: pause before delegation and expensive tools)*, and `autonomous` (auto-run within `max_tool_calls`, pause only for broad crawls).
- **Resilient Kafka Event Pipeline:** Dead Letter Queue (`research.events.dlq`), Postgres-backed idempotent deduplication (`INSERT ... ON CONFLICT DO NOTHING`), and an embedded versioned Schema Registry (`schema_version: "1.0"`).
- **Isolated Pure-Python UI:** `ui/` communicates strictly over HTTP/SSE to `:8000` with zero backend imports — rendering live event timelines, MCP plugin toggles, Previous Sessions with LLM titles, clickable Source Cards, and one-click `.md` report export.

---

## Requirements

- **Python** ≥ 3.12
- **[uv](https://docs.astral.sh/uv/)** package manager
- **Docker** (runs PostgreSQL 17, Apache Kafka `apache/kafka:latest`, and Kafka UI via `docker-compose.yml`)
- **API Keys:** `DEEPSEEK_API_KEY` (active LLM, `deepseek-flash`). Optional: `TAVILY_API_KEY` (paid web search plugin), `GITHUB_TOKEN`, `SEC_USER_AGENT`.

---

## Setup

### 1) Install dependencies
```bash
uv sync --extra ui
```
Workspace members (`a2a-server` and `mcp-server`) resolve inside the same `uv` workspace. Copy `.env.example` to `.env` (and configure `a2a-server/.env` and `mcp-server/.env` as needed):

```bash
cp .env.example .env
```

Key environment variables (see [.env.example](.env.example) for the full list):
- `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`, `DEEPSEEK_API_KEY`, `DEEPSEEK_MAX_TOKENS`
- `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_HOST`, `POSTGRES_PORT`
- `KAFKA_BOOTSTRAP_SERVERS`, `KAFKA_EVENTS_TOPIC`, `KAFKA_DLQ_TOPIC`, `KAFKA_CONSUMER_GROUP`, `KAFKA_AUTO_OFFSET_RESET`, `EVENT_DEDUP_TTL_SECONDS`
- `AGENT_URL=http://localhost:8002/agent/`
- `MCP_PLUGIN_SERVER_URL=http://localhost:8001` (legacy `MCP_SERVER_URL=http://localhost:8001/mcp`)
- Optional: `TAVILY_API_KEY`, `GITHUB_TOKEN`, `SEC_USER_AGENT`

---

## Running the Stack

### Single-command launcher (recommended)
```bash
# Start Docker Compose (Postgres + Kafka + Kafka UI), MCP (:8001), A2A (:8002), Orchestrator (:8000), and Streamlit UI (:8501)
uv run --extra ui python start_all.py --with-docker

# If Docker Compose is already running:
uv run --extra ui python start_all.py

# Backend services only (skip Streamlit UI):
uv run python start_all.py --no-ui
```

### Manual startup (per service)
```bash
# 1. Infrastructure
docker compose up -d

# 2. MCP plugin server (:8001)
cd mcp-server && uv run mcp-start

# 3. A2A sub-agent server (:8002)
cd a2a-server && uv run a2a-start

# 4. Main orchestrator (:8000) — on Windows without --reload, use python main.py so psycopg uses SelectorEventLoop
uv run python main.py

# 5. Streamlit UI (:8501)
uv run --extra ui streamlit run ui/app.py
```

---

## MCP Knowledge Plugins (Read-Only)

`mcp-server/` mounts each provider as an independent Streamable HTTP endpoint alongside `GET /plugins`. Users can **connect, disconnect, or add custom HTTP MCP plugins** live from the UI (or via `/research/plugins/*`) with zero restarts:

| Plugin | Endpoint | Cost / Key | Tools |
|---|---|---|---|
| **arXiv** | `/arxiv/mcp` | Free, keyless | `arxiv_search`, `arxiv_get_paper` |
| **GitHub** | `/github/mcp` | Free (optional `GITHUB_TOKEN`) | `github_search_repos`, `github_get_readme`, `github_search_code` |
| **SEC EDGAR** | `/sec/mcp` | Free (`SEC_USER_AGENT`) | `sec_search_companies`, `sec_get_filings`, `sec_get_company_facts` |
| **PyPI & npm** | `/packages/mcp` | Free, keyless | `pypi_get_package`, `npm_get_package`, `npm_search_packages` |
| **Hacker News** | `/hn/mcp` | Free, keyless | `hn_search_stories`, `hn_get_comments` |
| **OSV / CVE** | `/osv/mcp` | Free, keyless | `osv_check_package`, `osv_get_vulnerability` |
| **Tavily** | `/tavily/mcp` | Paid (`TAVILY_API_KEY`) | `tavily_search`, `tavily_extract`, `tavily_crawl`, `tavily_map`, `tavily_research`* |

\* `tavily_research` is intentionally filtered out on connection in `MCPPluginManager` so sub-agents remain bounded under step-by-step budget and HITL control. The legacy unified endpoint remains at `http://localhost:8001/mcp`.

---

## API Endpoints

### Main Orchestrator (`http://localhost:8000/docs`)
- `GET /` · `GET /health` — welcome & health check
- `GET /research/policy` — autonomy levels, defaults, Kafka connection, DLQ counters, idempotency telemetry, and schema summary
- `GET /research/dlq?limit=50` — inspect dead-lettered events (`research.events.dlq`)
- `GET /research/schemas` · `/research/schemas/{subject}` · `/research/schemas/{subject}/{version}` — export versioned event JSON Schemas and SHA-256 fingerprints
- `POST /research/chat` — send a query (`thread_id`, `autonomy_level`, `max_tool_calls`, `include_tavily`)
- `GET /research/session/{thread_id}/stream` — live SSE event stream (Kafka-backed with in-memory fallback)
- `GET /research/session/{thread_id}/events` — recent structured progress events (polling)
- `GET /research/session/{thread_id}/interrupts` — pending orchestrator and sub-agent HITL interrupts
- `POST /research/session/{thread_id}/resume` — unified HITL resume (orchestrator or sub-agent via `context_id`)
- `GET /research/session/{thread_id}/state` · `/history` — checkpoint snapshot and history
- `GET /research/sessions` · `POST /research/session/{thread_id}/title` — Postgres session browser and LLM title generation
- `GET /research/plugins` · `POST /research/plugins/{id}/{connect,disconnect}` · `POST /research/plugins/custom` · `DELETE /research/plugins/{id}` — runtime MCP plugin proxy routes

### A2A Server (`http://localhost:8002`)
- `GET /agent/.well-known/agent-card.json` — A2A 1.0 Agent Card
- `POST /agent/` — A2A 1.0 JSON-RPC endpoint
- `GET /health` · `GET /events/dlq` — health check (with `event_schema_version`) and sub-agent publish DLQ buffer
- `GET /plugins` · `POST /plugins/{id}/{connect,disconnect}` · `POST /plugins/custom` · `DELETE /plugins/{id}` — direct plugin manager endpoints

---

## Testing & Verification (Zero API Credits)

```bash
# Run all 28 unit tests (DLQ, idempotency, schema registry + drift check, eval harness)
.venv\Scripts\python.exe -m unittest tests/test_kafka_dlq.py tests/test_kafka_idempotency.py tests/test_kafka_schemas.py tests/test_eval_harness.py -v

# Run the offline policy, citation, cost, and schema evaluation suite
uv run python -m evals.runner
```

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — Annotated walkthrough with Mermaid sequence diagrams (MCP, A2A 1.0, Kafka resiliency, two-tier HITL)
- [docs/labs.md](docs/labs.md) — Four runnable hands-on labs (0-credit due diligence, `supervised` HITL, Kafka resiliency, custom MCP plugin)
- [evals/README.md](evals/README.md) — Zero-credit offline evaluation harness guide
- [AGENTS.md](AGENTS.md) — Architecture invariants and checkpoint log
- [ROADMAP.md](ROADMAP.md) — Completed phases and historical checkpoint tracker

---

## Project Structure

```text
deep-research-engine/
├── main.py                      # Orchestrator FastAPI app (SelectorEventLoop on win32)
├── start_all.py                 # Single cross-platform launcher (--with-docker, --no-ui)
├── src/
│   ├── core/                    # events.py (Kafka + DLQ), idempotency.py, schemas.py, policy.py
│   └── research/                # agent.py, checkpointer.py, controller.py, delegate_tool.py, service.py, state.py
├── a2a-server/                  # Remote A2A 1.0 domain sub-agent server & MCPPluginManager
├── mcp-server/                  # FastMCP 4 read-only plugin servers (/arxiv, /github, /sec, /packages, /hn, /osv, /tavily)
├── ui/                          # Isolated HTTP-only Streamlit client, Source Cards & .md export
├── docs/                        # architecture.md, labs.md, and engineering notes
├── evals/                       # Zero-credit offline policy, citation, cost & schema harness
├── tests/                       # Unit & contract-drift tests
├── docker-compose.yml           # PostgreSQL 17, Apache Kafka, Kafka UI
└── .env.example                 # Documented environment variables
```

---

## Contributing & Architecture Ideas

Issues, PRs, and architecture discussions are welcome! Please read [AGENTS.md](AGENTS.md) before opening a PR so core invariants stay intact (sub-agent-only MCP, read-only knowledge MCPs, two-tier HITL, zero hardcoded secrets, and Windows `SelectorEventLoop` compatibility).

If you want to push this **A2A + MCP + Kafka** architecture further, here are concrete areas open for exploration and community contributions:

1. **Multi-agent horizontal scaling & discovery:** Register multiple independent A2A specialist servers (each with its own `AgentCard` and scoped MCP servers) and route delegations dynamically via card capabilities rather than a single `AGENT_URL`.
2. **A2A cancellation & timeout propagation:** Wire end-to-end task cancellation and deadline propagation from the UI/orchestrator down through `delegate_research_task` into running sub-agent loops and MCP HTTP requests.
3. **DLQ replay CLI & multi-partition Kafka:** Add a safe admin command to inspect and selectively replay fixed events from `research.events.dlq`, and benchmark multi-partition `research.events` throughput with concurrent sub-agent bursts.
4. **Scoped per-plugin rate limits & circuit breakers:** Add per-MCP-provider token-bucket limits and automatic half-open circuit breaking in `MCPPluginManager` so a slow upstream API never stalls parallel sub-agents.
5. **Cross-platform deployment profiles:** Add hardened `docker-compose` profiles and startup env validation for running orchestrator, A2A, and MCP services in containers across environments.
6. **Additional read-only MCP verticals:** Contribute new keyless, read-only knowledge plugins following `mcp-server/src/tools/` (for example, PubMed / ClinicalTrials.gov for biomedical research, or Federal Register / FRED for regulatory and macro research).

Have a different idea for structuring remote agents, MCP isolation, or event streaming? Open an issue describing the architectural trade-off and start a discussion.

---

## License

MIT
