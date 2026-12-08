from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from rdagent_win.agent import AgentConfig, run_research
from rdagent_win.data import generate_demo_panel, load_panel
from rdagent_win.evaluation import EvaluationConfig, calculate_execution_returns, evaluate_factor
from rdagent_win.factors import FactorSpec, build_candidate_catalog, compute_factor
from rdagent_win.proposal import create_llm_strategy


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
        self.assertGreaterEqual(len(catalog), 80)
        for family in (
            "log_market_cap",
            "market_cap_rank",
            "turnover",
            "turnover_volatility",
            "amount_liquidity",
        ):
            spec = next(item for item in catalog if item.family == family and item.window == 10)
            factor = compute_factor(self.panel, spec)
            self.assertEqual(len(factor), len(self.panel))
            self.assertGreater(factor.notna().mean(), 0.5, family)

        spec = next(item for item in catalog if item.family == "volume_shock" and item.window == 10)
        factor = compute_factor(self.panel, spec)
        self.assertEqual(len(factor), len(self.panel))
        self.assertGreater(factor.notna().mean(), 0.5)

    def test_extended_columns_are_preserved(self) -> None:
        for column in ("turnover", "float_mv", "market_cap_rank", "raw_close", "adj_factor"):
            self.assertIn(column, self.panel.columns)

    def test_neutralized_factor_has_low_size_exposure(self) -> None:
        catalog = build_candidate_catalog(include_neutralized=True)
        neutralized = next(
            item for item in catalog if item.family == "momentum" and item.window == 10 and item.neutralized
        )
        factor = compute_factor(self.panel, neutralized)
        frame = pd.DataFrame(
            {
                "factor": factor,
                "size": np.log(self.panel["float_mv"].replace(0, np.nan)),
                "liquidity": np.log1p(self.panel["amount"].replace(0, np.nan)),
            }
        ).dropna()
        correlations = []
        for _, group in frame.groupby(level="date"):
            if len(group) >= 10:
                corr = group["factor"].corr(group["size"])
                if pd.notna(corr):
                    correlations.append(corr)
        self.assertGreater(len(correlations), 0)
        self.assertLess(abs(float(np.mean(correlations))), 0.02)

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

    def test_fee_reduces_net_return(self) -> None:
        spec = FactorSpec(
            family="momentum",
            window=5,
            name="mom_5",
            formula="close / close.shift(5) - 1",
            rationale="test",
            complexity=1,
        )
        no_fee, _ = evaluate_factor(self.panel, spec, EvaluationConfig(min_ic_days=5, fee_rate=0.0))
        with_fee, _ = evaluate_factor(self.panel, spec, EvaluationConfig(min_ic_days=5, fee_rate=0.0001))
        self.assertAlmostEqual(no_fee.valid.gross_return_annual, with_fee.valid.gross_return_annual)
        self.assertGreater(with_fee.valid.transaction_cost_annual, 0)
        self.assertLess(with_fee.valid.net_return_annual, no_fee.valid.net_return_annual)

    def test_execution_return_timing(self) -> None:
        index = pd.MultiIndex.from_product(
            [pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), ["A"]]
        )
        index.names = ["date", "instrument"]
        panel = pd.DataFrame(
            {"open": [10.0, 10.5, 11.0], "close": [10.2, 10.7, 11.5]},
            index=index,
        )
        next_open = calculate_execution_returns(panel, entry_delay=1, exit_mode="next_open")
        next_close = calculate_execution_returns(panel, entry_delay=1, exit_mode="next_close")
        self.assertAlmostEqual(next_open.iloc[0], 11.0 / 10.5 - 1.0)
        self.assertAlmostEqual(next_close.iloc[0], 11.5 / 10.5 - 1.0)

    def test_deepseek_strategy_detection(self) -> None:
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=True):
            strategy = create_llm_strategy()
        self.assertIsNotNone(strategy)
        self.assertEqual(strategy.model, "deepseek-chat")
        self.assertEqual(strategy.api_base, "https://api.deepseek.com/v1")

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=True):
            strategy = create_llm_strategy(
                provider="deepseek",
                model="deepseek-reasoner",
                api_base="https://example.test/v1",
            )
        self.assertIsNotNone(strategy)
        self.assertEqual(strategy.model, "deepseek-reasoner")
        self.assertEqual(strategy.api_base, "https://example.test/v1")

        with patch.dict(os.environ, {}, clear=True):
            strategy = create_llm_strategy(provider="deepseek", api_key="direct-key")
        self.assertIsNotNone(strategy)
        self.assertEqual(strategy.api_key, "direct-key")

        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(create_llm_strategy(provider="deepseek"))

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
