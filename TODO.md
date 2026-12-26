# TODO — Architectural Suggestions & Future Directions

Curated backlog of improvements and ideas that build directly on this repository's **Orchestrator ↔ A2A 1.0 ↔ Pluggable MCP ↔ Kafka ↔ PostgreSQL** architecture. None of the items below are implemented yet.

---

## 1. Hardening the Existing Architecture

### A2A Orchestration & Control Plane
- [ ] **Multi-server A2A Agent Discovery:** Replace the single hardcoded `AGENT_URL` with a registry of independent A2A specialist servers (e.g., separate Tech, Finance, and Medical processes). Route delegations dynamically by inspecting each server's `/.well-known/agent-card.json` capabilities and skills.
- [ ] **End-to-End Cancellation & Timeout Propagation:** Propagate user-initiated task cancellations and run deadlines from the UI/orchestrator through `delegate_research_task` into running A2A sub-agent loops and in-flight MCP HTTP calls.
- [ ] **Parallel Sub-Agent Concurrency Guard:** Add a configurable cap on simultaneous A2A sub-agent invocations per session so fan-out research cannot overwhelm upstream APIs or LLM rate limits.

### MCP Plugin Isolation & Reliability
- [ ] **Per-Plugin Rate Limiting & Circuit Breakers:** Wrap each plugin adapter in `MCPPluginManager` with a token-bucket limiter and half-open circuit breaker so a slow or failing external API degrades gracefully without stalling parallel sub-agents.
- [ ] **Startup Health Probes & Auto-Reconnect:** Periodically re-check disconnected or errored MCP plugins and surface real-time health status in `/research/plugins`.
- [ ] **Scoped Auth & SSRF Guardrails for Custom Plugins:** Before connecting a user-registered custom MCP URL, reject private/loopback/link-local IP targets outside an explicit allowlist, and support per-plugin Bearer token headers sourced from environment variables.

### Kafka Event Streaming & Durability
- [ ] **DLQ Replay CLI:** Add a small admin command (`python -m src.core.dlq_replay`) to inspect, filter, and safely replay fixed dead-lettered events from `research.events.dlq` back onto `research.events` (relying on `processed_events` idempotency to avoid double processing).
- [ ] **Multi-Partition Throughput Config:** Parameterize `research.events` with multiple partitions (e.g., 3–6) in `docker-compose.yml` and benchmark ordered per-`thread_id` delivery under concurrent sub-agent bursts.
- [ ] **Automated `processed_events` Retention Job:** Wire `PostgresEventDeduplicator.prune_older_than_days()` into a lightweight startup or periodic cleanup hook so the idempotency table stays bounded over long deployments.
- [ ] **Live Schema Compatibility CI Check:** Add a CI step that diffs `GET /research/schemas` snapshots against the previous commit to catch accidental breaking event-contract changes before merge.

### Deployment & Operations
- [ ] **Containerized Service Profiles:** Add Dockerfiles and `docker-compose` profiles for `mcp-server`, `a2a-server`, and `orchestrator` alongside Postgres and Kafka, with explicit `healthcheck` dependencies and startup env validation.
- [ ] **Graceful Request-Boundary Auth & Rate Limiting:** Add optional API-key middleware on `/research/*` and `/plugins/*` for shared or hosted deployments.

---

## 2. What You Can Build on Top of This Architecture

Because the **control plane (A2A)**, **tool plane (MCP)**, **event plane (Kafka)**, and **UI (HTTP/SSE)** are already cleanly decoupled, you can repurpose or extend this foundation into several focused applications without rewriting the core engine:

- **Specialized Vertical Research Engines** *(add new read-only MCP plugins inside `mcp-server/src/tools/`)*:
  - **Biomedical Literature Review:** PubMed, ClinicalTrials.gov, Europe PMC, and `arXiv q-bio` plugins.
  - **Regulatory & Financial Compliance:** Federal Register, FRED macro indicators, and deeper SEC XBRL cross-filing comparison tools.
  - **Security Advisory Triage:** Combine `OSV / CVE`, NVD, and GitHub Security Advisories for automated dependency-risk briefs.
- **Enterprise Engineering Assistant (Internal DevOps / Platform):** Swap public knowledge MCPs for read-only internal MCPs (docs, runbooks, architecture ADRs, incident timelines) with `supervised` HITL gates before high-impact queries.
- **Multi-Agent Swarm Sandbox:** Spin up multiple domain A2A services with distinct models (e.g., fast local model for routing/triage, stronger model for synthesis) and compare cost, latency, and citation quality using `evals/`.
- **Alternative Clients / Integrations:** Attach a CLI client, Slack/Discord bot, or desktop UI to the exact same `:8000` REST + SSE endpoints without touching backend services.
- **Citation Verification & Export Pipeline:** Add a post-synthesis read-only URL/claim checker step emitting verification events onto `research.events`, plus HTML/PDF report exports alongside Markdown.
