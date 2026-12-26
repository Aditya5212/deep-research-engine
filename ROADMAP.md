# Deep Research Engine — 3-Phase Roadmap

This roadmap aligns **Deep Research Engine** around two goals:
1. A **production-ready research app** that produces verifiable, exportable reports.
2. An **open-source modern multi-agent reference blueprint** teaching **A2A**, pluggable **MCP**, **Kafka** decoupled event streaming (DLQ, idempotency, schema registry), **Postgres** checkpoints, and **two-tier HITL/autonomy**.

---

## UI Strategy Decision: Streamlit vs. Next.js

- **Phases 1 & 2 → Stay on Streamlit (`ui/`).**
  - Keeps iteration fast and pure-Python while we polish report deliverables, source cards, and vertical MCP workflows.
- **Phase 3 → Add optional Next.js showcase (`web/`).**
  - Because the backend (`:8000`) is already strictly decoupled behind REST + SSE (`/research/chat`, `/research/session/{id}/stream`, `/research/plugins/*`, `/research/sessions`), a polished Next.js frontend can be dropped in later with **zero backend refactoring**.

---

## Execution Protocol

- Work **one phase at a time**.
- Complete **browser-agent UI verification** at the end of every phase.
- **Ask for explicit approval** before starting the next phase.

---

## Phase 1 — Production Research App & Verifiable Delivery *(Streamlit)*

Goal: Turn every research run into a structured, verifiable, downloadable deliverable with clean session restore.

### Checklist
- [x] Structured report output format (Executive Summary, Key Findings, Gaps/Caveats, Numbered Sources)
- [x] Classified, clickable **Source Cards** (`arXiv`, `GitHub`, `SEC EDGAR`, `Bloomberg`, `Yahoo Finance`, `MCP Docs`, `A2A Spec`, or domain host) — `ui/reports.py`
- [x] One-click **`Download Report (.md)`** export (session metadata, metrics, body, extracted sources, execution event trace) — `ui/reports.py`
- [x] Dedicated lightweight **LLM session naming** persisted in Postgres (`session_titles` table + `POST /research/session/{thread_id}/title`)
- [x] **Previous Sessions** sidebar browser restoring messages, interrupts, and events without internal A2A thread pollution
- [x] Single cross-platform startup script (`start_all.py --with-docker`)
- [x] Live progressive Kafka Event Timeline (`st.status` + `Event Timeline` expander) and unified dual HITL panel
- [x] **Phase 1 browser-agent verification** (LLM titles, session restore, expanded `Source Cards (8)`, enabled `Download Report (.md)` button — verified on `session-794ccb99`)
- [x] **User approval to advance to Phase 2**

*(Future polish within Track 1: printable HTML/PDF export, automated dead-link/claim check, basic auth/rate limiting.)*

---

## Phase 2 — Vertical Depth & Pluggable Knowledge MCPs *(Streamlit)*

Goal: Move beyond generic web chat by deepening domain-specific, free, read-only knowledge search with strict cost governance.

### Checklist
- [x] Modular read-only MCP providers inside `mcp-server/src/tools/` mounted at independent Streamable HTTP endpoints (`/arxiv/mcp`, `/github/mcp`, `/sec/mcp`, `/tavily/mcp`, plus legacy `/mcp` and `/plugins`)
- [x] `MCPPluginManager` (`a2a-server/src/a2a_server/plugins.py`) for live runtime **Connect / Disconnect** and custom HTTP plugin registration
- [x] Orchestrator proxy routes (`/research/plugins/*`) keeping MCP strictly **sub-agent-only**
- [x] Sidebar **MCP Plugins** toggles and **Add Custom MCP Plugin** form
- [x] Hard per-run tool budget (`max_tool_calls`) and autonomy-level enforcement (`supervised` | `balanced` | `autonomous`)
- [x] Pick primary vertical focus to deepen first:
  - **Technical Due Diligence** (`arXiv`, `GitHub` + **PyPI/npm**, **Hacker News**, **OSV/CVE**) *(selected & implemented)*
  - Financial & Compliance (`SEC EDGAR` + FRED macro, Federal Register)
  - Biomedical Literature (`arXiv q-bio` + PubMed, ClinicalTrials.gov, Europe PMC)
- [x] Add deeper domain tools (`packages_tools.py`, `hackernews_tools.py`, `osv_tools.py`) + Source Card badges (`PyPI`, `npm`, `Hacker News`, `OSV / CVE`)
- [x] Verify **`supervised` dual HITL** (orchestrator **and** sub-agent `TASK_STATE_INPUT_REQUIRED` pause & resume) live in the browser UI — verified across 2 parallel `[tech]` sub-agents + 4 queued approval rounds (`session-84f00011`)
- [x] **Phase 2 browser-agent verification** (all 7 plugins rendered, `Tavily` disconnected, `Source Cards (30)` with `OSV / CVE`, `Hacker News`, `GitHub`, `PyPI` badges, `50` live Kafka events, `0` Tavily credits)
- [x] **User approval to advance to Phase 3**

---

## Phase 3 — Open-Source Multi-Agent Blueprint *(+ Optional Next.js Showcase)*

Goal: Package the repository as a flagship, runnable reference architecture for engineers learning modern multi-agent systems.

### Checklist
- [x] Interactive walkthrough docs & annotated Mermaid sequence diagrams ([docs/architecture.md](docs/architecture.md)) covering:
  - MCP plugin registration & runtime connect/disconnect
  - A2A 1.0 Agent Cards, task lifecycle, `context_id` thread reuse
  - Kafka decoupled event streaming (`research.events`, `research.events.dlq`) + SSE fallback + idempotency + schema registry
  - Two-tier HITL propagation & autonomy policy design
- [x] Embedded versioned JSON Schema registry (`src/core/schemas.py`, `GET /research/schemas`)
- [x] Reliability/cost eval harness — zero-credit offline mode ([evals/](evals/README.md): policy matrix, citation density, cost/budget, schema & duplicate event trace checks)
- [ ] Production deployment templates (`docker-compose` profiles, env validation, health checks)
- [x] Runnable "try this" labs ([docs/labs.md](docs/labs.md): 0-credit due diligence, `supervised` HITL, Kafka resiliency, custom MCP plugin)
- [ ] **Optional `web/` Next.js showcase frontend** consuming the exact same `:8000` REST + SSE endpoints (polished architecture inspector, live agent graph/swimlanes, report viewer)
- [ ] **Phase 3 browser-agent verification**
- [ ] **Final sign-off & release tagging**

---

## Completed Checkpoints Reference

| Checkpoint | Commit | Highlights |
|---|---|---|
| Checkpoint 1 | `04754a6` | Kafka SSE streaming, autonomy levels, dual HITL, sub-agent-only MCP |
| Checkpoint 2 | `ce1962b` | Pluggable read-only MCP servers (`arXiv`, `GitHub`, `SEC EDGAR`, `Tavily`) + UI toggles |
| Checkpoint 2.1 | `b3abd23` | Postgres session history, LLM session naming, `start_all.py` launcher |
| Checkpoint 3 | `fd74620` | `ROADMAP.md`, clickable Source Cards, one-click `.md` report download |
| Checkpoint 4 | `0c42478` | Technical Due Diligence MCP plugins (`PyPI/npm`, `Hacker News`, `OSV/CVE`) |
| Checkpoint 5 | `ba66416`, `b25a409`, `f8bfdd9` | Kafka Resiliency: Dead Letter Queue, Postgres idempotent consumers, versioned Schema Registry |
