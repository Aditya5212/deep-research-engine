# Runnable Labs — Hands-On Learning Guide

Four self-contained exercises to explore every architectural layer of **Deep Research Engine**. Start the full stack once before running the labs:

```bash
uv run --extra ui python start_all.py --with-docker
```

Services come up at:
- **Streamlit UI:** `http://localhost:8501`
- **Orchestrator API:** `http://localhost:8000/docs`
- **A2A Server:** `http://localhost:8002/agent/.well-known/agent-card.json`
- **MCP Plugin Server:** `http://localhost:8001/plugins`
- **Kafka UI:** `http://localhost:8080`

---

## Lab 1 — Zero-Credit Technical Due Diligence

**Goal:** Run a multi-source technical audit spending **0 Tavily credits**.

1. Open `http://localhost:8501`.
2. In the sidebar under **MCP Plugins**, click **Disconnect** on **Tavily** (and optionally uncheck *Allow paid Tavily web search*).
3. Set **Autonomy Level** to `balanced` and **Sub-Agent Tool Budget** to `8`.
4. Send a prompt such as:
   > *Run technical due diligence on the `fastapi` PyPI package: recent releases, license, known OSV/CVE advisories, GitHub activity, and Hacker News developer sentiment.*
5. Observe:
   - Tier 1 HITL pause in the orchestrator before spawning the `[tech]` sub-agent — click **Approve**.
   - Live Kafka events streaming into the **Event Timeline** expander (`subagent_started`, `tool_started`, `tool_finished`).
   - Structured report with **Source Cards** (`PyPI`, `GitHub`, `OSV / CVE`, `Hacker News`) and one-click **Download Report (.md)**.
   - LLM-generated session title appearing under **Previous Sessions**.

---

## Lab 2 — Two-Tier `supervised` HITL Pause & Resume

**Goal:** Watch both the orchestrator **and** remote A2A sub-agent pause for human approval via `TASK_STATE_INPUT_REQUIRED`.

1. Start a **New Session** in the sidebar.
2. Switch **Autonomy Level** to `supervised`.
3. Ask a focused question requiring 2 tool calls, e.g.:
   > *Check PyPI metadata and OSV vulnerabilities for `httpx`.*
4. Observe the two distinct approval tiers:
   - **Tier 1 (`source: orchestrator`):** Approves calling `delegate_research_task`.
   - **Tier 2 (`source: subagent:tech`):** Approves each individual MCP tool call (`pypi_get_package`, `osv_check_package`) — try clicking **Edit** to narrow arguments or **Reject** with feedback to see the sub-agent adapt.
5. Inspect pending state anytime via REST:
   ```bash
   curl http://localhost:8000/research/session/<your-thread-id>/interrupts
   ```

---

## Lab 3 — Kafka Resiliency: DLQ, Idempotency & Schema Registry

**Goal:** Verify all three Checkpoint 5 resiliency guarantees directly.

1. Run the full offline unit test suite (23 tests including contract-drift checks):
   ```bash
   .venv\Scripts\python.exe -m unittest tests/test_kafka_dlq.py tests/test_kafka_idempotency.py tests/test_kafka_schemas.py -v
   ```
2. Inspect live orchestrator telemetry:
   ```bash
   # Autonomy defaults + Kafka connection + idempotency counters + schema summary
   curl http://localhost:8000/research/policy

   # Dead-lettered messages captured by orchestrator and A2A server
   curl http://localhost:8000/research/dlq
   curl http://localhost:8002/events/dlq

   # Export versioned JSON Schemas & SHA-256 fingerprints
   curl http://localhost:8000/research/schemas
   curl http://localhost:8000/research/schemas/research.events/1.0
   ```
3. Open Kafka UI at `http://localhost:8080` and inspect both topics:
   - `research.events` — valid v1.0 lifecycle events keyed by `thread_id`
   - `research.events.dlq` — malformed JSON, invalid `event_type`, or unsupported `schema_version` envelopes
4. Optional: Set `KAFKA_CONSUMER_GROUP=my-local-group` and `KAFKA_AUTO_OFFSET_RESET=earliest` in `.env`, restart the orchestrator, and verify `idempotency.duplicates_skipped` increases while previously processed `event_id`s in Postgres `processed_events` are skipped cleanly.

---

## Lab 4 — Hot-Connect a Custom Read-Only MCP Plugin

**Goal:** Extend the sub-agent toolbelt at runtime with zero restarts.

1. Start any read-only Streamable HTTP MCP server (for example, a FastMCP server listening on `http://localhost:9001/mcp`).
2. Either use the **Add Custom MCP Plugin** form in the Streamlit sidebar, or call the orchestrator proxy directly:
   ```bash
   curl -X POST http://localhost:8000/research/plugins/custom \
     -H "Content-Type: application/json" \
     -d '{
       "id": "my_kb",
       "name": "Internal KB",
       "url": "http://localhost:9001/mcp",
       "description": "Read-only local docs search",
       "domains": ["tech", "general"],
       "auto_connect": true
     }'
   ```
3. Confirm it appears live in `GET http://localhost:8000/research/plugins` with `connected: true` and discovered `tools`.
4. Disconnect or remove it anytime:
   ```bash
   curl -X DELETE http://localhost:8000/research/plugins/my_kb
   ```

> **Security note:** Follow the repository rule — connect read-only knowledge MCPs only, and validate URLs before registering external endpoints.
