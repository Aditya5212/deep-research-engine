"""Pydantic schemas for evaluation cases, pricing tables, and reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalPricing(BaseModel):
    """Configurable per-million-token and per-tool-call cost assumptions (USD)."""

    input_per_million_usd: float = 0.27
    output_per_million_usd: float = 1.10
    tavily_call_usd: float = 0.008
    free_tool_call_usd: float = 0.0


class EvalExpectation(BaseModel):
    """Assertions checked deterministically against a recorded run."""

    min_citations: int = 1
    required_domains: list[str] = Field(default_factory=list)
    max_tool_calls: int = 8
    max_cost_usd: float = 0.50
    max_latency_s: float = 120.0
    max_tool_errors: int = 0
    expect_hitl: bool | None = None
    allow_schema_violations: bool = False
    allow_duplicate_events: bool = False
    expected_pass: bool = True


class RecordedRun(BaseModel):
    """Captured output and telemetry from an actual or fixture research run."""

    autonomy_level: Literal["supervised", "balanced", "autonomous"] = "balanced"
    reply_markdown: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    include_tavily: bool = False


class EvalCase(BaseModel):
    """A single reproducible evaluation case."""

    id: str
    title: str
    prompt: str
    domain: Literal["tech", "finance", "medical", "legal", "general"] = "tech"
    expect: EvalExpectation = Field(default_factory=EvalExpectation)
    recorded_run: RecordedRun = Field(default_factory=RecordedRun)


class CheckResult(BaseModel):
    """Result of one named check inside an evaluation case."""

    name: str
    passed: bool
    detail: str
    value: Any = None


class CaseResult(BaseModel):
    """Aggregated score and diagnostics for one evaluation case."""

    case_id: str
    title: str
    domain: str
    expected_pass: bool
    actual_pass: bool
    matched_expectation: bool
    score: float
    estimated_cost_usd: float
    free_tool_ratio: float
    citation_count: int
    unique_domains: list[str] = Field(default_factory=list)
    tool_calls_used: int
    schema_violations: int
    duplicate_events: int
    checks: list[CheckResult] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Full summary returned by the evaluation runner."""

    mode: Literal["offline_fixture", "markdown_report"]
    total_cases: int
    expectations_matched: int
    policy_matrix_passed: bool
    total_estimated_cost_usd: float
    avg_score: float
    policy_checks: list[CheckResult] = Field(default_factory=list)
    cases: list[CaseResult] = Field(default_factory=list)
