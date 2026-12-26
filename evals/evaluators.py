"""Deterministic, zero-credit evaluators for policy, citations, cost, and events."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from evals.schemas import CaseResult, CheckResult, EvalCase, EvalPricing, EvalReport
from src.core.events import DEFAULT_TOPIC
from src.core.policy import (
    EXPENSIVE_TOOLS,
    FREE_KNOWLEDGE_TOOLS,
    PAID_SEARCH_TOOLS,
    AutonomyLevel,
    build_orchestrator_interrupts,
)
from src.core.schemas import schema_registry

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\((https?://[^)\s]+)\)")
_RAW_URL_RE = re.compile(r"(?<![(\[])(https?://[^\s)>\]\"']+)")


def extract_urls(markdown: str) -> list[str]:
    """Extract unique HTTP(S) URLs from Markdown links and bare URLs."""
    seen: dict[str, None] = {}
    for match in _MD_LINK_RE.finditer(markdown):
        seen[match.group(1).rstrip(".,;:")] = None
    for match in _RAW_URL_RE.finditer(markdown):
        seen[match.group(1).rstrip(".,;:")] = None
    return list(seen.keys())


def evaluate_policy_matrix() -> list[CheckResult]:
    """Verify orchestrator and sub-agent HITL policy rules across all autonomy levels."""
    checks: list[CheckResult] = []
    # 1. Orchestrator rules (must never require direct MCP tools)
    sup_orch = build_orchestrator_interrupts(AutonomyLevel.SUPERVISED)
    bal_orch = build_orchestrator_interrupts(AutonomyLevel.BALANCED)
    aut_orch = build_orchestrator_interrupts(AutonomyLevel.AUTONOMOUS)

    checks.append(
        CheckResult(
            name="orchestrator_supervised_pauses_delegation",
            passed="delegate_research_task" in sup_orch,
            detail="supervised orchestrator pauses on delegate_research_task",
        )
    )
    checks.append(
        CheckResult(
            name="orchestrator_balanced_pauses_delegation",
            passed="delegate_research_task" in bal_orch,
            detail="balanced orchestrator pauses on delegate_research_task",
        )
    )
    checks.append(
        CheckResult(
            name="orchestrator_autonomous_auto_delegates",
            passed=aut_orch == {},
            detail="autonomous orchestrator auto-approves delegations",
        )
    )

    # 2. Sub-agent rules (if a2a-server is importable from workspace)
    try:
        import sys
        from pathlib import Path

        a2a_src = str(Path(__file__).resolve().parent.parent / "a2a-server" / "src")
        if a2a_src not in sys.path:
            sys.path.insert(0, a2a_src)
        from a2a_server.policy import (
            AutonomyLevel as SubAutonomyLevel,
            build_subagent_interrupts,
        )

        all_tools = sorted(FREE_KNOWLEDGE_TOOLS | PAID_SEARCH_TOOLS | EXPENSIVE_TOOLS)
        sup_sub = build_subagent_interrupts(SubAutonomyLevel.SUPERVISED, all_tools)
        bal_sub = build_subagent_interrupts(SubAutonomyLevel.BALANCED, all_tools)
        aut_sub = build_subagent_interrupts(SubAutonomyLevel.AUTONOMOUS, all_tools)

        checks.append(
            CheckResult(
                name="subagent_supervised_pauses_all_tools",
                passed=set(sup_sub.keys()) == set(all_tools),
                detail=f"paused on {len(sup_sub)}/{len(all_tools)} tools",
            )
        )
        checks.append(
            CheckResult(
                name="subagent_balanced_only_pauses_expensive",
                passed=set(bal_sub.keys()) == set(EXPENSIVE_TOOLS),
                detail=f"paused on {sorted(bal_sub.keys())}",
            )
        )
        checks.append(
            CheckResult(
                name="subagent_autonomous_only_pauses_broad_crawl",
                passed=set(aut_sub.keys()) == {"tavily_crawl", "tavily_research"},
                detail=f"paused on {sorted(aut_sub.keys())}",
            )
        )
    except Exception as exc:
        checks.append(
            CheckResult(
                name="subagent_policy_import",
                passed=False,
                detail=f"Could not import a2a_server.policy: {exc}",
            )
        )

    return checks


def estimate_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    tool_calls: list[dict[str, Any]],
    pricing: EvalPricing,
) -> tuple[float, float]:
    """Return ``(estimated_cost_usd, free_tool_ratio)`` for a run."""
    token_cost = (
        (max(0, input_tokens) / 1_000_000.0) * pricing.input_per_million_usd
        + (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_million_usd
    )
    free_count = 0
    paid_count = 0
    for call in tool_calls:
        name = str(call.get("name", ""))
        if name in PAID_SEARCH_TOOLS or name in EXPENSIVE_TOOLS:
            paid_count += 1
        else:
            free_count += 1
    tool_cost = (
        free_count * pricing.free_tool_call_usd
        + paid_count * pricing.tavily_call_usd
    )
    total_tools = free_count + paid_count
    free_ratio = (free_count / total_tools) if total_tools > 0 else 1.0
    return round(token_cost + tool_cost, 6), round(free_ratio, 3)


def evaluate_event_trace(
    events: list[dict[str, Any]],
    *,
    subject: str = DEFAULT_TOPIC,
) -> tuple[int, int, int, bool]:
    """Validate events against the Schema Registry and check for duplicates/HITL.

    Returns ``(schema_violations, duplicate_events, tool_errors, saw_hitl)``.
    """
    seen_ids: set[str] = set()
    schema_violations = 0
    duplicate_events = 0
    tool_errors = 0
    saw_hitl = False

    for raw in events:
        if not isinstance(raw, dict):
            schema_violations += 1
            continue
        try:
            validated = schema_registry.validate(subject, raw)
        except Exception:
            schema_violations += 1
            continue
        event_id = getattr(validated, "event_id", "")
        if event_id:
            if event_id in seen_ids:
                duplicate_events += 1
            else:
                seen_ids.add(event_id)
        event_type = str(raw.get("event_type", ""))
        if event_type == "tool_error":
            tool_errors += 1
        if event_type in {"hitl_required", "hitl_resolved"}:
            saw_hitl = True

    return schema_violations, duplicate_events, tool_errors, saw_hitl


def evaluate_case(case: EvalCase, pricing: EvalPricing) -> CaseResult:
    """Score a single recorded research run across citations, cost, budget, and events."""
    run = case.recorded_run
    exp = case.expect
    checks: list[CheckResult] = []

    urls = extract_urls(run.reply_markdown)
    domains = sorted({(urlparse(u).hostname or "").lower() for u in urls if urlparse(u).hostname})

    checks.append(
        CheckResult(
            name="min_citations",
            passed=len(urls) >= exp.min_citations,
            detail=f"{len(urls)} citations (min {exp.min_citations})",
            value=len(urls),
        )
    )

    missing_domains = [
        d for d in exp.required_domains if not any(d.lower() in host for host in domains)
    ]
    if exp.required_domains:
        checks.append(
            CheckResult(
                name="required_domains",
                passed=not missing_domains,
                detail=(
                    "all required domains cited"
                    if not missing_domains
                    else f"missing domains: {missing_domains}"
                ),
                value=domains,
            )
        )

    tool_count = len(run.tool_calls)
    checks.append(
        CheckResult(
            name="tool_budget",
            passed=tool_count <= exp.max_tool_calls,
            detail=f"{tool_count}/{exp.max_tool_calls} tool calls",
            value=tool_count,
        )
    )

    cost_usd, free_ratio = estimate_cost_usd(
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        tool_calls=run.tool_calls,
        pricing=pricing,
    )
    checks.append(
        CheckResult(
            name="cost_limit",
            passed=cost_usd <= exp.max_cost_usd,
            detail=f"${cost_usd:.5f} (max ${exp.max_cost_usd:.2f})",
            value=cost_usd,
        )
    )

    checks.append(
        CheckResult(
            name="latency_limit",
            passed=run.elapsed_s <= exp.max_latency_s,
            detail=f"{run.elapsed_s:.2f}s (max {exp.max_latency_s:.1f}s)",
            value=run.elapsed_s,
        )
    )

    schema_violations, duplicate_events, tool_errors, saw_hitl = evaluate_event_trace(run.events)
    if not exp.allow_schema_violations:
        checks.append(
            CheckResult(
                name="schema_compliance",
                passed=schema_violations == 0,
                detail=f"{schema_violations} schema violations",
                value=schema_violations,
            )
        )
    if not exp.allow_duplicate_events:
        checks.append(
            CheckResult(
                name="idempotent_trace",
                passed=duplicate_events == 0,
                detail=f"{duplicate_events} duplicate events",
                value=duplicate_events,
            )
        )
    checks.append(
        CheckResult(
            name="tool_error_limit",
            passed=tool_errors <= exp.max_tool_errors,
            detail=f"{tool_errors} tool errors (max {exp.max_tool_errors})",
            value=tool_errors,
        )
    )
    if exp.expect_hitl is not None:
        checks.append(
            CheckResult(
                name="hitl_expectation",
                passed=saw_hitl == exp.expect_hitl,
                detail=f"saw_hitl={saw_hitl} (expected {exp.expect_hitl})",
                value=saw_hitl,
            )
        )

    passed_count = sum(1 for c in checks if c.passed)
    score = round(passed_count / len(checks), 3) if checks else 1.0
    actual_pass = all(c.passed for c in checks)

    return CaseResult(
        case_id=case.id,
        title=case.title,
        domain=case.domain,
        expected_pass=exp.expected_pass,
        actual_pass=actual_pass,
        matched_expectation=(actual_pass == exp.expected_pass),
        score=score,
        estimated_cost_usd=cost_usd,
        free_tool_ratio=free_ratio,
        citation_count=len(urls),
        unique_domains=domains,
        tool_calls_used=tool_count,
        schema_violations=schema_violations,
        duplicate_events=duplicate_events,
        checks=checks,
    )


def format_markdown_summary(report: EvalReport) -> str:
    """Render an evaluation report as a crisp Markdown summary table."""
    lines = [
        "# Deep Research Engine — Evaluation Summary",
        "",
        f"- **Mode:** `{report.mode}` (0 LLM credits used)",
        f"- **Policy matrix:** {'PASS' if report.policy_matrix_passed else 'FAIL'}",
        f"- **Expectations matched:** {report.expectations_matched}/{report.total_cases}",
        f"- **Average score:** {report.avg_score:.2f}",
        f"- **Total estimated cost:** ${report.total_estimated_cost_usd:.5f}",
        "",
        "| Case | Domain | Expected | Actual | Score | Citations | Tools | Free % | Est. Cost | Schema Err | Dupes |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report.cases:
        lines.append(
            f"| `{c.case_id}` | {c.domain} | {'PASS' if c.expected_pass else 'FAIL'} "
            f"| {'PASS' if c.actual_pass else 'FAIL'} | {c.score:.2f} "
            f"| {c.citation_count} | {c.tool_calls_used} | {int(c.free_tool_ratio * 100)}% "
            f"| ${c.estimated_cost_usd:.5f} | {c.schema_violations} | {c.duplicate_events} |"
        )
    failing = [c for c in report.cases if not c.matched_expectation or not c.actual_pass]
    if failing:
        lines.extend(["", "## Failed Checks Detail"])
        for c in failing:
            bad = [ck for ck in c.checks if not ck.passed]
            if bad:
                lines.append(f"- **`{c.case_id}`** ({'expected regression' if not c.expected_pass else 'UNEXPECTED FAIL'}):")
                for ck in bad:
                    lines.append(f"  - `{ck.name}`: {ck.detail}")
    return "\n".join(lines) + "\n"
