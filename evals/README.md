# Evaluation Harness (`evals/`) — Zero-Credit Mode

Deterministic reliability, policy, citation, cost, and event-contract evaluation suite designed to run **without spending DeepSeek or Tavily credits**.

## Run Offline Fixture Suite

```bash
uv run python -m evals.runner
```

Checks:
- **Autonomy & HITL Policy Matrix:** verifies `supervised`, `balanced`, and `autonomous` rules across both orchestrator and A2A sub-agent policies.
- **Citation Density & Required Domains:** counts unique cited URLs and verifies expected authoritative domains (`pypi.org`, `github.com`, `osv.dev`, etc.).
- **Budget & Cost Estimates:** computes token cost using configurable `EvalPricing`, tool budget utilization, and free-vs-paid tool ratio.
- **Kafka Event Trace Integrity:** validates every event against `EventSchemaRegistry` (`src/core/schemas.py`), flags duplicate `event_id`s, and counts `tool_error` / HITL transitions.
- **Negative Control (`regression_guard_control`):** intentionally broken fixture proving the harness catches missing citations, budget overruns, duplicate events, and schema drift (`v9.9`).

## Score Any Exported Markdown Report

```bash
uv run python -m evals.runner --report-md path/to/report.md --min-citations 3
```

Save structured artifacts with `--output-json eval_report.json --output-md eval_report.md`.

## Optional: Running Live Evals at Zero Cost with Local Models

Both the orchestrator and A2A server use `ChatOpenAI`, so you can point `DEEPSEEK_BASE_URL` at any local OpenAI-compatible server (e.g., Ollama, vLLM, LM Studio) with `include_tavily=false` to run full live research evaluations with zero API spend.
