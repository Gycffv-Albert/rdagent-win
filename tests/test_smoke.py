from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rdagent_win.agent import AgentConfig, run_research
from rdagent_win.data import generate_demo_panel, load_panel
from rdagent_win.evaluation import EvaluationConfig, evaluate_factor
from rdagent_win.factors import FactorSpec, build_candidate_catalog, compute_factor


class FactorAgentSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        raw = generate_demo_panel(n_instruments=16, n_periods=220, seed=7)
        self.data_path = self.root / "panel.csv"
        raw.to_csv(self.data_path, index=False, encoding="utf-8-sig")
        self.panel = load_panel(self.data_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_catalog_and_factor_compute(self) -> None:
        catalog = build_candidate_catalog()
        self.assertGreaterEqual(len(catalog), 50)
        spec = next(item for item in catalog if item.family == "volume_shock" and item.window == 10)
        factor = compute_factor(self.panel, spec)
        self.assertEqual(len(factor), len(self.panel))
        self.assertGreater(factor.notna().mean(), 0.5)

    def test_single_factor_evaluation(self) -> None:
        spec = FactorSpec(
            family="momentum",
            window=5,
            name="mom_5",
            formula="close / close.shift(5) - 1",
            rationale="test",
            complexity=1,
        )
        result, factor = evaluate_factor(
            self.panel,
            spec,
            EvaluationConfig(min_ic_days=5),
        )
        self.assertEqual(len(factor), len(self.panel))
        self.assertGreater(result.train.days, 0)
        self.assertGreater(result.valid.days, 0)
        self.assertGreater(result.test.days, 0)

    def test_end_to_end_run(self) -> None:
        output = self.root / "run"
        result_dir, ranked = run_research(
            panel=self.panel,
            config=AgentConfig(rounds=2, batch_size=3, min_ic_days=5),
            output_dir=output,
            data_source=str(self.data_path),
        )
        self.assertEqual(result_dir, output)
        self.assertGreaterEqual(len(ranked), 6)
        for name in ("results.csv", "trace.jsonl", "knowledge.json", "summary.md", "best_factor.csv"):
            self.assertTrue((result_dir / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
