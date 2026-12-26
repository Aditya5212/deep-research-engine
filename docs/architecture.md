# Deep Research Engine — Multi-Agent Architecture Blueprint

This guide explains how **Deep Research Engine** combines four modern multi-agent patterns into a single runnable reference stack:

1. **A2A 1.0** for typed agent-to-agent task delegation and human-in-the-loop pause/resume
2. **Pluggable read-only MCP servers** wired exclusively to domain sub-agents
3. **Apache Kafka** for decoupled, resilient event streaming (with **DLQ**, **Postgres idempotency**, and a **versioned Schema Registry**)
4. **Two-tier HITL & Autonomy Policy** (`supervised` | `balanced` | `autonomous`) with hard tool budgets

---

## 1. System Topology

```mermaid
flowchart LR
    UI["Streamlit UI (:8501)<br/>ui/app.py"]
    ORCH["Orchestrator API (:8000)<br/>FastAPI + LangGraph"]
    A2A["A2A Sub-Agent Server (:8002)<br/>a2a-server/"]
    MCP["FastMCP 4 Plugin Server (:8001)<br/>mcp-server/"]
    KAFKA["Apache Kafka (:9092)<br/>research.events &amp; research.events.dlq"]
    KUI["Kafka UI (:8080)"]
    PG["PostgreSQL 17 (:5432)<br/>checkpoints, session_titles, processed_events"]

    UI -->|"POST /research/chat, /resume<br/>GET /research/plugins/*"| ORCH
    ORCH -->|"SSE /stream &amp; polling /events"| UI
    ORCH -->|"A2A 1.0 JSON-RPC / SSE<br/>(task dispatch &amp; HITL resume)"| A2A
    A2A -->|"MCP Streamable HTTP<br/>(/arxiv, /github, /sec, /packages, /hn, /osv, /tavily)"| MCP
    ORCH <-->|"Produce &amp; consume<br/>(keyed by thread_id)"| KAFKA
    A2A -->|"Produce sub-agent events"| KAFKA
    KAFKA -.-> KUI
    ORCH <--> PG
    A2A <--> PG
```

### Core Architectural Separation

| Channel | Protocol | Responsibility |
|---|---|---|
| **Control & Task Plane** | A2A 1.0 HTTP/JSON-RPC + SSE (`:8002/agent/`) | Delegating sub-questions, returning artifacts, propagating `TASK_STATE_INPUT_REQUIRED`, resuming paused sub-agents |
| **Tool & Knowledge Plane** | MCP Streamable HTTP (`:8001/*/mcp`) | Read-only external knowledge search — wired **only** to A2A sub-agents, never directly to the orchestrator |
| **Event & Observability Plane** | Kafka (`research.events`, `research.events.dlq`) | Streaming real-time progress steps, tool calls, HITL transitions, and errors to the orchestrator and UI |
| **Durability Plane** | PostgreSQL 17 (`:5432`) | LangGraph conversation checkpoints, `session_titles`, and `processed_events` idempotency table |

> **Key learning distinction:** Kafka is **not** used to dispatch tasks or approvals between agents. Keeping A2A for synchronous/streaming RPC control and Kafka for decoupled observability prevents tight coupling while letting both services fail gracefully independently.

---

## 2. Pluggable MCP Registration & Runtime Connect/Disconnect

`mcp-server/src/server.py` mounts every knowledge provider as an independent FastMCP 4 Streamable HTTP endpoint alongside a discovery manifest at `GET /plugins`:

| Plugin ID | Mount Path | Cost / Auth | Tools |
|---|---|---|---|
| `arxiv` | `/arxiv/mcp` | Free, keyless | `arxiv_search`, `arxiv_get_paper` |
| `github` | `/github/mcp` | Free (optional `GITHUB_TOKEN`) | `github_search_repos`, `github_get_readme`, `github_search_code` |
| `sec_edgar` | `/sec/mcp` | Free (`SEC_USER_AGENT`) | `sec_search_companies`, `sec_get_filings`, `sec_get_company_facts` |
| `packages` | `/packages/mcp` | Free, keyless | `pypi_get_package`, `npm_get_package`, `npm_search_packages` |
| `hackernews` | `/hn/mcp` | Free, keyless | `hn_search_stories`, `hn_get_comments` |
| `osv` | `/osv/mcp` | Free, keyless | `osv_check_package`, `osv_get_vulnerability` |
| `tavily` | `/tavily/mcp` | Paid (`TAVILY_API_KEY`) | `tavily_search`, `tavily_extract`, `tavily_crawl`, `tavily_map`, `tavily_research` |

`MCPPluginManager` (`a2a-server/src/a2a_server/plugins.py`) owns a live `MCPAdapter` session per plugin. The UI never connects to `:8001` or `:8002` directly — it calls orchestrator proxy routes (`/research/plugins/*`).

```mermaid
sequenceDiagram
    participant UI as Streamlit UI (:8501)
    participant Orch as Orchestrator (:8000)
    participant A2A as A2A Server (:8002)
    participant MCP as FastMCP Server (:8001)

    Note over A2A,MCP: Startup Discovery
    A2A->>MCP: GET /plugins (manifest)
    MCP-->>A2A: Plugin metadata &amp; mount URLs
    loop Default-enabled free plugins
        A2A->>MCP: Open MCPAdapter session (/arxiv/mcp, ...)
        MCP-->>A2A: Available tool definitions
    end

    Note over UI,MCP: Runtime Toggle (Zero Restart)
    UI->>Orch: POST /research/plugins/tavily/disconnect
    Orch->>A2A: Proxy POST /plugins/tavily/disconnect
    A2A->>MCP: Close MCPAdapter session
    A2A-->>Orch: {"id": "tavily", "connected": false}
    Orch-->>UI: Updated plugin status

    Note over UI,MCP: Custom External MCP Plugin
    UI->>Orch: POST /research/plugins/custom
    Orch->>A2A: Proxy POST /plugins/custom (URL validated)
    A2A->>MCP: Open MCPAdapter session &amp; list_tools()
    A2A-->>UI: Plugin live for matching domains
```

> **Note:** `tavily_research` is intentionally filtered out in `MCPPluginManager.connect()` so sub-agents execute bounded, step-by-step tool calls under budget and HITL control.

---

## 3. A2A 1.0 Task Lifecycle & `context_id` Reuse

The A2A server exposes its `AgentCard` at `GET /agent/.well-known/agent-card.json` and JSON-RPC 1.0 endpoint at `POST /agent/`. Each call to `delegate_research_task` (`src/research/delegate_tool.py`) builds a `SendMessageRequest` carrying:

- `context_id`: `None` spawns a fresh isolated sub-agent thread; passing an existing `context_id` continues that thread with its Postgres checkpointed memory.
- `metadata`: `domain`, `parent_thread_id`, `run_id`, `autonomy_level`, `max_tool_calls`, `include_tavily`, and optional `resume_decisions`.

```mermaid
sequenceDiagram
    participant Orch as Orchestrator (delegate_tool.py)
    participant Exec as ResearchAgentExecutor (A2A)
    participant Agent as Domain Sub-Agent (LangGraph)
    participant PG as Postgres Checkpointer

    Orch->>Exec: SendMessageRequest (context_id, domain, metadata)
    Exec-->>Orch: Task (TASK_STATE_SUBMITTED)
    Exec-->>Orch: StatusUpdate (TASK_STATE_WORKING)

    Exec->>Agent: astream(messages, thread_id=context_id)
    Agent->>PG: Load/save checkpoints for context_id

    alt Sub-agent hits HITL interrupt
        Exec-->>Orch: DataArtifact (status="input_required", interrupts)
        Exec-->>Orch: StatusUpdate (TASK_STATE_INPUT_REQUIRED)
        Note over Orch: Saves pending_subagent_interrupts[context_id]
        Orch->>Exec: SendMessageRequest (same context_id, resume_decisions)
        Exec->>Agent: Command(resume={"decisions": [...]})
    end

    Agent-->>Exec: Final synthesis, citations, confidence, gaps
    Exec-->>Orch: DataArtifact (status="completed")
    Exec-->>Orch: Task completed
```

### Handling Multiple Concurrent Sub-Agents

When the orchestrator delegates two or more sub-questions in parallel (for example, two `[tech]` sub-agents inspecting security advisories and community sentiment):

1. Each delegation gets its own unique `context_id` and `task_id`.
2. Both sub-agents emit Kafka events keyed by the **parent orchestrator's `thread_id`**, so they stay ordered inside the same session timeline.
3. Each event carries `source: "subagent:<domain>"`, `run_id`, `data.context_id`, and `data.task_id` so the UI and orchestrator correlate events cleanly without cross-talk.
4. Any sub-agent that pauses stores its interrupt independently under `pending_subagent_interrupts[context_id]`.

---

## 4. Kafka Event Streaming & Three-Layer Resiliency

Both producers emit JSON events to `research.events` (default 1 partition, keyed by `thread_id`). The orchestrator runs **one shared background `AIOKafkaConsumer`** started in FastAPI `lifespan` (`src/core/events.py`) to avoid per-SSE consumer-group rebalance lag, fanning out to per-thread `asyncio.Queue` subscribers for `GET /research/session/{thread_id}/stream` (SSE) and `/events` (polling).

When Kafka is unavailable, publishing still delivers immediately to the local in-memory SSE queues without crashing requests.

### Resiliency Pipeline (Checkpoint 5)

```mermaid
flowchart TD
    IN["Raw Kafka Message<br/>(research.events)"]
    DEC["1. Decode UTF-8 &amp; JSON Object"]
    SCH["2. Schema Registry Validation<br/>src/core/schemas.py"]
    IDEM["3. Idempotency Gate<br/>src/core/idempotency.py"]
    FAN["4. Local Buffer + SSE Fan-Out"]
    DLQ["Dead Letter Queue<br/>research.events.dlq<br/>(GET /research/dlq)"]
    SKIP["Skip Duplicate<br/>(duplicates_skipped++)"]

    IN --> DEC
    DEC -->|"UnicodeDecodeError / JSONDecodeError / TypeError"| DLQ
    DEC --> SCH
    SCH -->|"UnsupportedSchemaVersionError / ValidationError"| DLQ
    SCH -->|"Valid ResearchEvent (legacy defaults to v1.0)"| IDEM
    IDEM -->|"Already in L1 or processed_events"| SKIP
    IDEM -->|"First-seen event_id"| FAN
```

| Layer | Module | Problem Solved | Inspection Endpoint |
|---|---|---|---|
| **1. Dead Letter Queue** | `src/core/events.py`, `a2a-server/src/a2a_server/events.py` | Prevents poison messages or bad payloads from being silently dropped or crashing the consumer loop. Truncates payloads at 8192 chars. | `GET /research/dlq`, A2A `GET /events/dlq` |
| **2. Idempotent Consumers** | `src/core/idempotency.py` | Guarantees at-most-once processing across Kafka retries, rebalances, or worker restarts via atomic `INSERT ... ON CONFLICT (event_id) DO NOTHING RETURNING event_id` on Postgres `processed_events` + O(1) LRU+TTL L1 cache. | `GET /research/policy` (`idempotency` object) |
| **3. Schema Registry** | `src/core/schemas.py` | Acts like shared TypeScript interfaces for event JSON: stamps `schema_version` (`"1.0"`), generates deterministic SHA-256 `schema_id` fingerprints, enforces backward compatibility, and rejects unsupported versions to DLQ. | `GET /research/schemas`, `/schemas/{subject}/{version}` |

### Offset Discipline & Self-Echo Separation

- Same-process orchestrator publishes are tracked in a bounded `_self_published` LRU so Kafka loopbacks increment `loopback_skipped` instead of inflating `duplicates_skipped`.
- Set `KAFKA_CONSUMER_GROUP=<stable-name>` (and optionally `KAFKA_AUTO_OFFSET_RESET=earliest`) to enable manual `consumer.commit()` after each message is either processed or routed to DLQ.

---

## 5. Two-Tier HITL & Autonomy Policy

Policy lives in `src/core/policy.py` (orchestrator) and is mirrored in `a2a-server/src/a2a_server/policy.py` (sub-agents). Every run also enforces a hard `max_tool_calls` budget (`1`–`50`, default `8`).

| Autonomy Level | Orchestrator (`delegate_research_task`) | Free Knowledge MCPs (`arXiv`, `GitHub`, `SEC`, `PyPI/npm`, `HN`, `OSV`) | `tavily_search` / `tavily_map` | `tavily_extract` / `tavily_crawl` / `tavily_research` |
|---|---|---|---|---|
| `supervised` | Pause for HITL | Pause for HITL | Pause for HITL | Pause for HITL |
| `balanced` *(default)* | Pause for HITL | Auto-run within budget | Auto-run within budget | Pause for HITL |
| `autonomous` | Auto-approve | Auto-run within budget | Auto-run within budget | Auto-run `extract`; pause for `crawl` / `research` |

```mermaid
sequenceDiagram
    participant User
    participant Orch as Orchestrator (:8000)
    participant A2A as Sub-Agent (:8002)

    User->>Orch: POST /research/chat (autonomy_level="supervised")
    Note over Orch: Tier 1 HITL — delegate_research_task paused
    Orch-->>User: interrupted=true, source="orchestrator"

    User->>Orch: POST /research/session/{id}/resume (approve)
    Orch->>A2A: SendMessageRequest (approved delegation)
    Note over A2A: Tier 2 HITL — tool call paused (TASK_STATE_INPUT_REQUIRED)
    A2A-->>Orch: status="input_required", context_id, interrupts
    Orch-->>User: interrupted=true, source="subagent:tech", context_id

    User->>Orch: POST /research/session/{id}/resume (approve, context_id)
    Orch->>A2A: SendMessageRequest (resume_decisions=[approve])
    A2A-->>Orch: Completed findings + citations
    Orch-->>User: Final report + Source Cards + Download (.md)
```

---

## 6. Key Source Modules

| Layer | Path | Responsibility |
|---|---|---|
| Core Events | `src/core/events.py` | `EventType`, `ResearchEvent`, `DeadLetterEvent`, `ResearchEventBus` |
| Idempotency | `src/core/idempotency.py` | `EventDeduplicator`, `InMemoryEventDeduplicator`, `PostgresEventDeduplicator` |
| Schema Registry | `src/core/schemas.py` | `EventSchemaRegistry`, `schema_registry`, compatibility checks |
| Autonomy Policy | `src/core/policy.py` | `AutonomyLevel`, tool tiers, orchestrator HITL rules |
| Orchestrator API | `src/research/controller.py` | REST + SSE routes, plugin proxy, DLQ & schema inspection |
| Orchestrator Service | `src/research/service.py` | Unified HITL resume, lifecycle events, LLM session naming |
| A2A Client Tool | `src/research/delegate_tool.py` | A2A 1.0 protobuf client & `TASK_STATE_INPUT_REQUIRED` state |
| A2A Plugin Manager | `a2a-server/src/a2a_server/plugins.py` | Live per-plugin `MCPAdapter` registry |
| MCP Server | `mcp-server/src/server.py` | FastMCP 4 mount points & `/plugins` manifest |
| UI Client & Reports | `ui/app.py`, `ui/client.py`, `ui/reports.py` | Pure-Python HTTP client, Source Cards, `.md` export |
