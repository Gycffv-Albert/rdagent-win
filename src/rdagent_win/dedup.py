from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DedupResult:
    duplicate: bool
    duplicate_of: str | None = None
    correlation: float | None = None


class FactorDeduplicator:
    """Detect highly correlated candidates using a fixed panel sample."""

    def __init__(
        self,
        panel: pd.DataFrame,
        threshold: float = 0.95,
        max_dates: int = 80,
        max_instruments: int = 80,
        end_date: pd.Timestamp | None = None,
    ) -> None:
        self.threshold = threshold
        dates = pd.DatetimeIndex(panel.index.get_level_values("date").unique()).sort_values()
        if end_date is not None:
            dates = dates[dates <= pd.Timestamp(end_date)]
        if len(dates) > max_dates:
            positions = np.linspace(0, len(dates) - 1, max_dates, dtype=int)
            dates = dates[np.unique(positions)]
        self.sample_by_date: list[tuple[pd.Timestamp, list[str]]] = []
        instruments = pd.Index(panel.index.get_level_values("instrument").unique()).sort_values()
        for date in dates:
            try:
                day_index = panel.loc[date].index
            except KeyError:
                continue
            chosen = [str(instrument) for instrument in instruments if instrument in day_index][:max_instruments]
            if chosen:
                self.sample_by_date.append((date, chosen))
        self.items: list[tuple[str, np.ndarray]] = []

    def _fingerprint(self, series: pd.Series) -> np.ndarray:
        values: list[float] = []
        for date, instruments in self.sample_by_date:
            try:
                day_values = series.xs(date, level="date")
            except KeyError:
                values.extend([np.nan] * len(instruments))
                continue
            day_rank = day_values.rank(method="average", pct=True) - 0.5
            values.extend(day_rank.reindex(instruments).to_numpy(dtype=float))
        return np.asarray(values, dtype=float)

    def check(self, series: pd.Series, name: str) -> DedupResult:
        fingerprint = self._fingerprint(series)
        best_corr: float | None = None
        best_name: str | None = None
        for previous_name, previous in self.items:
            valid = np.isfinite(fingerprint) & np.isfinite(previous)
            if int(valid.sum()) < 50:
                continue
            left = fingerprint[valid]
            right = previous[valid]
            if float(np.std(left)) <= 0 or float(np.std(right)) <= 0:
                continue
            corr = float(abs(np.corrcoef(left, right)[0, 1]))
            if np.isfinite(corr) and (best_corr is None or corr > best_corr):
                best_corr = corr
                best_name = previous_name
        if best_corr is not None and best_corr >= self.threshold:
            return DedupResult(True, best_name, best_corr)
        self.items.append((name, fingerprint))
        return DedupResult(False, best_name, best_corr)
