from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rdagent_win.agent import AgentConfig, run_research
from rdagent_win.data import generate_demo_panel, load_panel
from rdagent_win.ui import load_factor_series, load_run_detail, scan_runs


class DashboardDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.runs_dir = self.root / "runs"
        raw = generate_demo_panel(n_instruments=12, n_periods=180, seed=11)
        data_path = self.root / "panel.csv"
        raw.to_csv(data_path, index=False, encoding="utf-8-sig")
        panel = load_panel(data_path)
        self.run_dir, _ = run_research(
            panel=panel,
            config=AgentConfig(rounds=1, batch_size=3, min_ic_days=5),
            output_dir=self.runs_dir / "test-run",
            data_source=str(data_path),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_scan_and_load_run(self) -> None:
        runs = scan_runs(self.runs_dir)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["id"], "test-run")
        self.assertEqual(runs[0]["count"], 3)

        detail = load_run_detail(self.runs_dir, "test-run")
        self.assertEqual(len(detail["results"]), 3)
        self.assertIn("summary", detail)
        self.assertGreater(len(detail["families"]), 0)

    def test_factor_series(self) -> None:
        series = load_factor_series(self.runs_dir, "test-run")
        self.assertGreater(len(series["dates"]), 0)
        self.assertEqual(len(series["dates"]), len(series["long_short_cumulative"]))

    def test_rejects_path_traversal(self) -> None:
        with self.assertRaises(ValueError):
            load_run_detail(self.runs_dir, "../outside")


if __name__ == "__main__":
    unittest.main()
