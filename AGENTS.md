# AGENTS.md — Deep Research Engine

Living guide for humans and coding agents working on this repository. Updated at each implementation checkpoint.

## Architecture Invariants

1. **Sub-agent-only MCP**: External knowledge MCP tools (`arXiv`, `GitHub`, `SEC EDGAR`, `PyPI & npm`, `Hacker News`, `OSV / CVE`, `Tavily`) are wired **exclusively** to `a2a-server` domain sub-agents. The main orchestrator (`src/research/`) must **never** connect directly to MCP tools — it only plans, delegates via `delegate_research_task`, enforces autonomy/budgets, surfaces HITL interrupts, and synthesizes cited reports.
2. **Two-tier HITL & Autonomy Levels**: Both orchestrator and sub-agents enforce `AutonomyLevel` (`supervised` | `balanced` | `autonomous`):
   - `supervised`: HITL before every delegation and every sub-agent tool call.
   - `balanced` *(default)*: HITL before orchestrator delegation and before expensive/broad sub-agent tools (`tavily_extract`, `tavily_crawl`, `tavily_research`). Free knowledge MCPs and `tavily_search` auto-run within budget.
   - `autonomous`: Auto-approves delegations and tools within `max_tool_calls`; pauses only for `tavily_crawl` / `tavily_research`.
3. **Kafka Event Streaming (`research.events` + `research.events.dlq`)**: Orchestrator (`src/core/events.py`) and A2A sub-agents (`a2a-server/src/a2a_server/events.py`) publish typed `ResearchEvent` payloads keyed by the orchestrator's `thread_id`. This bus is for **decoupled event streaming/observability** (task dispatch and HITL resume run over A2A 1.0 HTTP/JSON-RPC, not Kafka). Orchestrator consumes via a single shared consumer, serves SSE on `GET /research/session/{thread_id}/stream` (plus polling `GET /research/session/{thread_id}/events`) with in-memory fallback when Kafka is down, and routes malformed or failed events to `research.events.dlq` (inspectable via `GET /research/dlq` and A2A `GET /events/dlq`).
4. **Read-Only Knowledge MCPs Only**: New MCP providers (`arXiv`, `GitHub`, `SEC EDGAR`) must expose **free, read-only knowledge search** tools only — no write, PR, issue, or account-management actions.
5. **Windows `psycopg` Event Loop Rule**: On Windows without `--reload`, `uvicorn 0.58+` defaults to `ProactorEventLoop`, which breaks `psycopg` async pooling. Always start via `uv run python main.py` / `uv run a2a-start` (which select `SelectorEventLoop` on `win32`) or pass `--reload`.
6. **Zero Secret Exposure**: Never hardcode or commit API keys; keep `.env` files ignored and document all env vars in `.env.example`.

## Key Modules

| Layer | Path | Purpose |
|---|---|---|
| Core events & Kafka | `src/core/events.py`, `src/core/idempotency.py`, `src/core/schemas.py` | `EventType`, `ResearchEvent`, `DeadLetterEvent`, `ResearchEventBus` (Kafka + DLQ + SSE), `PostgresEventDeduplicator` / `InMemoryEventDeduplicator`, `EventSchemaRegistry` |
| Autonomy & policy | `src/core/policy.py` | `AutonomyLevel`, orchestrator interrupt rules |
| Orchestrator API | `src/research/controller.py` | `/research/policy`, `/dlq`, `/schemas`, `/sessions`, `/plugins/*`, `/chat`, `/session/{id}/{stream,events,interrupts,resume,state,history}` |
| Launcher | `start_all.py` | Single cross-platform script launching MCP, A2A, Orchestrator, and Streamlit UI (`--with-docker`, `--no-ui`) |
| Orchestrator service | `src/research/service.py` | Lifecycle events, unified orchestrator + sub-agent HITL resume, `RunMetadataCollector` |
| Orchestrator agent | `src/research/agent.py` | Autonomy-cached DeepSeek agent (tools: `delegate_research_task`, `list_delegated_tasks`) |
| A2A client tool | `src/research/delegate_tool.py` | A2A 1.0 client, `TASK_STATE_INPUT_REQUIRED` propagation |
| A2A sub-agent | `a2a-server/src/a2a_server/` | Domain agents, `MCPPluginManager`, `ToolBudgetAndEventMiddleware`, sub-agent HITL, Kafka publisher |
| MCP plugin server | `mcp-server/` | FastMCP 4 plugins: `/arxiv/mcp`, `/github/mcp`, `/sec/mcp`, `/packages/mcp`, `/hn/mcp`, `/osv/mcp`, `/tavily/mcp`, legacy `/mcp`, `/plugins` manifest |
| UI | `ui/` | Isolated pure-Python Streamlit HTTP client with live Kafka event timeline, MCP plugin toggles, Source Cards & `.md` export (`uv run --extra ui streamlit run ui/app.py`) |
| Blueprint docs | `docs/` | `architecture.md` (Mermaid diagrams across MCP/A2A/Kafka/HITL), `labs.md` (4 runnable hands-on labs) |
| Eval harness & tests | `evals/`, `tests/` | Zero-credit offline policy/citation/cost/schema evaluation harness (`python -m evals.runner`) and 28 unit/contract-drift tests |

## Checkpoint Log

- **[Checkpoint 6 — Phase 3 Blueprint Docs, Labs & Zero-Credit Eval Harness]** *(2026-12-27, commit `9bd2d7f`)*
  - Added [docs/architecture.md](docs/architecture.md) (Mermaid topology + sequence diagrams for MCP, A2A 1.0, Kafka resiliency, and two-tier HITL) and [docs/labs.md](docs/labs.md) (4 runnable hands-on labs).
  - Added zero-credit offline evaluation harness in `evals/` (`schemas.py`, `evaluators.py`, `cases.json`, `runner.py`, `README.md`) verifying policy matrix, citation density/domains, budgets/costs, and Kafka event schema/duplication integrity. Verified with 28 unit tests (`tests/test_eval_harness.py` + Kafka suites).
  - Decided to skip optional `web/` Next.js frontend and focus `README.md` strictly on the built A2A + MCP + Kafka architecture, Mermaid data-flow graph, and community contribution ideas.

- **[Checkpoint 5 (complete) — Kafka Resiliency: Step 3 Schema Registry]** *(2026-12-27, commit `f8bfdd9`)*
  - Added embedded versioned `EventSchemaRegistry` in `src/core/schemas.py` with canonical JSON Schema generation, deterministic SHA-256 `schema_id` fingerprints, backward-compatibility checks, and `UnsupportedSchemaVersionError` / `SchemaCompatibilityError`.
  - Added `schema_version` (`"1.0"`) to `ResearchEvent`, `DeadLetterEvent`, and A2A `SubagentEventPublisher.emit()` (with pre-publish `KNOWN_EVENT_TYPES` and `dict` validation + DLQ capture).
  - Wired registry validation into `ResearchEventBus._handle_raw_message()` (legacy unversioned events default to `"1.0"`; unknown versions route to `research.events.dlq`).
  - Added `GET /research/schemas`, `GET /research/schemas/{subject}`, `GET /research/schemas/{subject}/{version}`, `schemas` summary on `GET /research/policy`, and `event_schema_version` on A2A `GET /health`.
  - *Next:* Phase 3 blueprint (`ROADMAP.md`).

- **[Checkpoint 5 (step 2 committed) — Kafka Resiliency: Step 2 Idempotent Consumers]** *(2026-12-27, commit `b25a409`)*
  - Added modular deduplication backends in `src/core/idempotency.py` (`EventDeduplicator` ABC, `InMemoryEventDeduplicator` O(1) LRU+TTL, `PostgresEventDeduplicator` using atomic `INSERT ... ON CONFLICT (event_id) DO NOTHING RETURNING event_id` on `processed_events` with L1 cache and graceful DB fallback).
  - Wired `PostgresEventDeduplicator` into `main.py` lifespan and `ResearchEventBus._claim_and_record()` (separating same-process `loopback_skipped` from true `duplicates_skipped`).
  - Added optional `KAFKA_CONSUMER_GROUP` (with post-process/DLQ manual offset commits when stable), `KAFKA_AUTO_OFFSET_RESET`, and `EVENT_DEDUP_TTL_SECONDS`, plus `idempotency` telemetry on `GET /research/policy`.
  - Verified with 15 unit tests (`tests/test_kafka_dlq.py`, `tests/test_kafka_idempotency.py`) and live Postgres + Kafka replay verification.
  - *Next:* Step 3 (schema versioning / contract registry) → Phase 3 blueprint.

- **[Checkpoint 5 (step 1 committed) — Kafka Resiliency: Step 1 Dead Letter Queue]** *(2026-12-26, commit `ba66416`)*
  - Added `DeadLetterEvent` envelope and `research.events.dlq` (`KAFKA_DLQ_TOPIC`) routing in `src/core/events.py` (`ResearchEventBus._handle_raw_message` / `_record_dlq`) and `a2a-server/src/a2a_server/events.py` (`SubagentEventPublisher._record_dlq`).
  - Consumer decode/JSON/schema/null failures forward to `research.events.dlq` and buffer locally (`deque(maxlen=200)`) without crashing the consumer loop; publish serialization errors forward to the DLQ topic, while broker outages buffer locally to avoid double timeouts.
  - Added `GET /research/dlq`, A2A `GET /events/dlq`, and DLQ status fields on `GET /research/policy` and A2A `GET /health`. Verified with 7 unit tests in `tests/test_kafka_dlq.py`.
  - *Next:* Step 2 (idempotent consumers) → Step 3 (schema versioning / contract registry) → Phase 3 blueprint.

- **[Checkpoint 4 — Phase 2 Technical Due Diligence Vertical]** *(2026-12-26, commit `0c42478`)*
  - Added 3 free, keyless, read-only MCP plugins inside `mcp-server/src/tools/`: `packages_tools.py` (`/packages/mcp`: `pypi_get_package`, `npm_get_package`, `npm_search_packages`), `hackernews_tools.py` (`/hn/mcp`: `hn_search_stories`, `hn_get_comments`), and `osv_tools.py` (`/osv/mcp`: `osv_check_package`, `osv_get_vulnerability`).
  - Wired all 7 new tools into `FREE_KNOWLEDGE_TOOLS`, `DOMAIN_TOOL_ALLOWLIST["tech"]`, `MCPPluginManager`, `tech` sub-agent prompt, and `ui/reports.py` Source Card badges (`PyPI`, `npm`, `Hacker News`, `OSV / CVE`).

- **[Checkpoint 3 — ROADMAP.md, Source Cards & Markdown Export]** *(2026-12-26, commit `fd74620`)*
  - Added [ROADMAP.md](ROADMAP.md) defining the two-track vision: **Track 1** (usable research app with verifiable report deliverables) and **Track 2** (open-source multi-agent reference blueprint + vertical/eval expansion paths).
  - Added `ui/reports.py` (`classify_source`, `extract_sources`, `build_markdown_export`, `make_report_filename`) and wired **Source Cards** + one-click **Download Report (`.md`)** into `ui/app.py` (including metadata, extracted numbered sources, and execution event trace).

- **[Checkpoint 2.1 — Session History & Single Launcher]** *(2026-12-26, commit `b3abd23`)*
  - Added `GET /research/sessions` (parameterized query against Postgres `checkpoints` left-joined with `session_titles`, filtering out internal A2A sub-agent threads) and **Previous Sessions** sidebar browser in `ui/app.py` (restores chat history, interrupts, and events via `on_click` callback).
  - Added dedicated lightweight LLM session naming (`generate_session_title` in `src/research/service.py` running concurrently on each session's first prompt and persisted in Postgres `session_titles`, plus `POST /research/session/{thread_id}/title` for on-demand/backfill naming).
  - Added `start_all.py` to launch all 4 services in dependency order with prefixed logs and graceful `Ctrl+C` teardown (`--with-docker`, `--no-ui`).

- **[Checkpoint 2 — Phase D Pluggable Knowledge MCPs Complete]** *(2026-12-26, commit `ce1962b`)*
  - Split `mcp-server/` into modular read-only tool providers (`src/tools/{arxiv,github,sec_edgar,tavily}_tools.py`) mounted as independent FastMCP 4 Streamable HTTP plugins (`/arxiv/mcp`, `/github/mcp`, `/sec/mcp`, `/tavily/mcp`) plus `/plugins` manifest and backward-compatible `/mcp`.
  - Added `MCPPluginManager` (`a2a-server/src/a2a_server/plugins.py`) managing live per-plugin `MCPAdapter` sessions so users can **connect / disconnect** built-in or custom HTTP MCP plugins at runtime (zero restart required).
  - Proxied plugin control routes through orchestrator (`/research/plugins/*`) so the UI stays single-endpoint and MCP remains strictly sub-agent-only.
  - Added **MCP Plugins** connect/disconnect controls and custom plugin registration form to the Streamlit sidebar (`ui/app.py`).
  - *Next:* Phase 3 (B) — dedicated Markdown report download & structured source cards.

- **[Checkpoint 1 — Phase A/C Core Complete]** *(2026-12-26, commit `04754a6`)*
  - Added Kafka `ResearchEventBus` (`research.events`) + SSE `/stream` + polling `/events` with in-memory fallback.
  - Added `AutonomyLevel` (`supervised` / `balanced` / `autonomous`) and `max_tool_calls` budget enforcement across orchestrator and sub-agents.
  - Removed direct `MCPAdapter` usage from the orchestrator — MCP tools now live exclusively on A2A sub-agents.
  - Enabled A2A `astream()` live step/tool streaming and two-tier HITL propagation (`TASK_STATE_INPUT_REQUIRED` → orchestrator → UI → sub-agent `Command(resume=...)`).
  - *Next:* Phase 2 — add modular free read-only knowledge MCPs (`arXiv`, `GitHub`, `SEC EDGAR`) inside `mcp-server/src/tools/`.
