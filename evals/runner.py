"""CLI runner for zero-credit reliability, policy, citation, and cost evaluations.

Usage:
    # Offline fixture suite (0 LLM tokens, 0 Tavily credits)
    uv run python -m evals.runner

    # Evaluate a downloaded Markdown report produced by the Streamlit UI
    uv run python -m evals.runner --report-md path/to/report.md --min-citations 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.evaluators import (
    evaluate_case,
    evaluate_policy_matrix,
    format_markdown_summary,
)
from evals.schemas import EvalCase, EvalExpectation, EvalPricing, EvalReport, RecordedRun

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "cases.json"


def run_offline_suite(cases_path: Path = DEFAULT_CASES_PATH) -> EvalReport:
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    pricing = EvalPricing(**raw.get("pricing", {}))
    cases = [EvalCase(**item) for item in raw.get("cases", [])]

    policy_checks = evaluate_policy_matrix()
    policy_ok = all(c.passed for c in policy_checks)
    results = [evaluate_case(case, pricing) for case in cases]
    avg_score = round(sum(r.score for r in results) / len(results), 3) if results else 1.0
    total_cost = round(sum(r.estimated_cost_usd for r in results), 6)
    matched = sum(1 for r in results if r.matched_expectation)

    return EvalReport(
        mode="offline_fixture",
        total_cases=len(results),
        expectations_matched=matched,
        policy_matrix_passed=policy_ok,
        total_estimated_cost_usd=total_cost,
        avg_score=avg_score,
        policy_checks=policy_checks,
        cases=results,
    )


def evaluate_markdown_file(
    report_path: Path,
    *,
    min_citations: int = 3,
    required_domains: list[str] | None = None,
) -> EvalReport:
    text = report_path.read_text(encoding="utf-8")
    case = EvalCase(
        id=report_path.stem,
        title=f"Report check: {report_path.name}",
        prompt="(evaluated from exported Markdown file)",
        domain="general",
        expect=EvalExpectation(
            min_citations=min_citations,
            required_domains=required_domains or [],
            expected_pass=True,
        ),
        recorded_run=RecordedRun(reply_markdown=text),
    )
    policy_checks = evaluate_policy_matrix()
    result = evaluate_case(case, EvalPricing())
    return EvalReport(
        mode="markdown_report",
        total_cases=1,
        expectations_matched=1 if result.matched_expectation else 0,
        policy_matrix_passed=all(c.passed for c in policy_checks),
        total_estimated_cost_usd=result.estimated_cost_usd,
        avg_score=result.score,
        policy_checks=policy_checks,
        cases=[result],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-credit Deep Research Engine evaluator")
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to offline JSON fixture suite.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="Score a single exported Markdown report file instead of the fixture suite.",
    )
    parser.add_argument("--min-citations", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.report_md is not None:
        report = evaluate_markdown_file(args.report_md, min_citations=args.min_citations)
    else:
        report = run_offline_suite(args.cases)

    md = format_markdown_summary(report)
    print(md)

    if args.output_json is not None:
        args.output_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if args.output_md is not None:
        args.output_md.write_text(md, encoding="utf-8")

    all_ok = report.policy_matrix_passed and report.expectations_matched == report.total_cases
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
