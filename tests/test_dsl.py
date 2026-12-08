from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from rdagent_win.agent import AgentConfig, run_research
from rdagent_win.data import generate_demo_panel, load_panel
from rdagent_win.dedup import FactorDeduplicator
from rdagent_win.evaluation import EvaluationConfig, evaluate_factor
from rdagent_win.dsl import canonicalize_expression, evaluate_expression
from rdagent_win.factors import build_candidate_catalog, compute_factor
from rdagent_win.generation import DSLLLMProposalStrategy, MutationProposalStrategy


class DSLFactorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        raw = generate_demo_panel(n_instruments=14, n_periods=200, seed=13)
        self.data_path = self.root / "panel.csv"
        raw.to_csv(self.data_path, index=False, encoding="utf-8-sig")
        self.panel = load_panel(self.data_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_safe_dsl_evaluation(self) -> None:
        factor = evaluate_expression(self.panel, "-1 * ts_std(ret, 10)")
        self.assertEqual(len(factor), len(self.panel))
        self.assertGreater(factor.notna().mean(), 0.7)

        self.assertIn("pb", self.panel.columns)
        pb_factor = evaluate_expression(self.panel, "-log(pb)")
        self.assertGreater(pb_factor.notna().mean(), 0.7)
        pb_rank = evaluate_expression(self.panel, "cs_rank(-pb)")
        self.assertGreater(pb_rank.notna().mean(), 0.7)

    def test_rejects_unsafe_syntax(self) -> None:
        unsafe = [
            "__import__('os')",
            "close.__class__",
            "getattr(close, 'shape')",
            "[x for x in close]",
        ]
        for expression in unsafe:
            with self.assertRaises(ValueError):
                canonicalize_expression(expression)

    def test_pb_factor_families(self) -> None:
        catalog = build_candidate_catalog(windows=(5,), include_neutralized=False)
        pb_specs = [spec for spec in catalog if spec.family.startswith("pb_")]
        self.assertGreaterEqual(len(pb_specs), 4)
        for spec in pb_specs:
            values = compute_factor(self.panel, spec)
            self.assertEqual(len(values), len(self.panel))
            self.assertGreater(values.notna().mean(), 0.4)

    def test_mutation_generates_unique_dsl_factors(self) -> None:
        strategy = MutationProposalStrategy(seed=17)
        specs = strategy.propose(8, [])
        self.assertEqual(len(specs), 8)
        self.assertTrue(all(spec.family == "dsl" for spec in specs))
        self.assertEqual(len({spec.formula for spec in specs}), 8)

    def test_llm_expression_parsing(self) -> None:
        content = json.dumps(
            {
                "candidates": [
                    {
                        "expression": "-1 * ts_std(ret, 5)",
                        "hypothesis": "short-term low volatility",
                        "rationale": "test candidate",
                    }
                ]
            }
        )
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return body

        strategy = DSLLLMProposalStrategy(
            model="fake-model",
            api_base="https://example.test/v1",
            api_key="fake-key",
        )
        spec = build_candidate_catalog(windows=(5,))[0]
        history, _ = evaluate_factor(self.panel, spec, EvaluationConfig(min_ic_days=5))
        captured = {}

        def fake_urlopen(request, timeout):
            captured["body"] = request.data
            return FakeResponse()

        with patch("rdagent_win.generation.urllib.request.urlopen", side_effect=fake_urlopen):
            specs = strategy.propose(1, [history])
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].formula, "-1 * ts_std(ret, 5)")
        self.assertNotIn(b"test_ic", captured["body"])
    def test_signal_deduplication(self) -> None:
        factor = evaluate_expression(self.panel, "-1 * ts_mean((high - low) / close, 5)")
        cutoff = pd.DatetimeIndex(self.panel.index.get_level_values("date").unique()).sort_values()[120]
        dedup = FactorDeduplicator(self.panel, threshold=0.95, end_date=cutoff)
        self.assertTrue(all(date <= cutoff for date, _ in dedup.sample_by_date))
        first = dedup.check(factor, "first")
        second = dedup.check(factor * 2.0, "second")
        self.assertFalse(first.duplicate)
        self.assertTrue(second.duplicate)
        self.assertGreater(second.correlation or 0, 0.99)
        self.assertEqual(second.duplicate_of, "first")

    def test_dsl_agent_end_to_end(self) -> None:
        output = self.root / "dsl-run"
        result_dir, ranked = run_research(
            panel=self.panel,
            config=AgentConfig(rounds=1, batch_size=3, min_ic_days=5, generator="dsl"),
            output_dir=output,
            data_source=str(self.data_path),
        )
        self.assertTrue((result_dir / "results.csv").exists())
        self.assertEqual(len(ranked), 3)
        self.assertTrue(all(item.spec.family == "dsl" for item in ranked))
        results = pd.read_csv(result_dir / "results.csv", encoding="utf-8-sig")
        self.assertIn("duplicate_of", results.columns)


if __name__ == "__main__":
    unittest.main()
