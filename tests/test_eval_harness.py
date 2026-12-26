"""Unit tests for the zero-credit reliability, policy, citation, and cost eval harness."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.evaluators import estimate_cost_usd, evaluate_policy_matrix, extract_urls  # noqa: E402
from evals.runner import evaluate_markdown_file, run_offline_suite  # noqa: E402
from evals.schemas import EvalPricing  # noqa: E402


class TestEvalHarness(unittest.TestCase):
    def test_offline_fixture_suite_matches_all_expectations(self) -> None:
        report = run_offline_suite()
        self.assertTrue(report.policy_matrix_passed, report.policy_checks)
        self.assertEqual(report.total_cases, 3)
        self.assertEqual(report.expectations_matched, 3)

        by_id = {c.case_id: c for c in report.cases}
        self.assertTrue(by_id["tech_dd_zero_credit_fastapi"].actual_pass)
        self.assertEqual(by_id["tech_dd_zero_credit_fastapi"].free_tool_ratio, 1.0)
        self.assertTrue(by_id["supervised_hitl_httpx"].actual_pass)

        # Negative control must fail actual checks cleanly
        control = by_id["regression_guard_control"]
        self.assertFalse(control.actual_pass)
        self.assertEqual(control.schema_violations, 1)
        self.assertEqual(control.duplicate_events, 1)
        self.assertGreater(control.tool_calls_used, 2)

    def test_policy_matrix_passes_both_orchestrator_and_subagent(self) -> None:
        checks = evaluate_policy_matrix()
        self.assertGreaterEqual(len(checks), 6)
        self.assertTrue(all(c.passed for c in checks), checks)

    def test_extract_urls_handles_markdown_and_bare_links_without_dupes(self) -> None:
        md = (
            "See [FastAPI](https://pypi.org/project/fastapi/) and "
            "https://github.com/fastapi/fastapi. Duplicate: https://pypi.org/project/fastapi/"
        )
        urls = extract_urls(md)
        self.assertEqual(
            urls,
            [
                "https://pypi.org/project/fastapi/",
                "https://github.com/fastapi/fastapi",
            ],
        )

    def test_cost_estimator_separates_free_and_paid_tools(self) -> None:
        pricing = EvalPricing(
            input_per_million_usd=0.27,
            output_per_million_usd=1.10,
            tavily_call_usd=0.01,
            free_tool_call_usd=0.0,
        )
        cost, free_ratio = estimate_cost_usd(
            input_tokens=1_000_000,
            output_tokens=0,
            tool_calls=[
                {"name": "arxiv_search"},
                {"name": "github_search_repos"},
                {"name": "tavily_search"},
                {"name": "tavily_extract"},
            ],
            pricing=pricing,
        )
        self.assertAlmostEqual(cost, 0.29, places=5)
        self.assertAlmostEqual(free_ratio, 0.5, places=3)

    def test_evaluate_markdown_report_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample_report.md"
            path.write_text(
                "## Findings\n"
                "1. [PyPI](https://pypi.org/project/fastapi/)\n"
                "2. [GitHub](https://github.com/fastapi/fastapi)\n"
                "3. [OSV](https://osv.dev/list?q=fastapi)\n",
                encoding="utf-8",
            )
            report = evaluate_markdown_file(path, min_citations=3)
            self.assertEqual(report.expectations_matched, 1)
            self.assertEqual(report.cases[0].citation_count, 3)


if __name__ == "__main__":
    unittest.main()
