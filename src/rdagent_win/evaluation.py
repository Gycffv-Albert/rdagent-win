from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .factors import FactorSpec, compute_factor


@dataclass(frozen=True)
class EvaluationConfig:
    horizon: int = 1
    train_ratio: float = 0.60
    valid_ratio: float = 0.20
    min_coverage: float = 0.60
    quantile: float = 0.20
    min_ic_days: int = 10
    fee_rate: float = 0.0001
    entry_delay: int = 1
    exit_mode: str = "next_open"


@dataclass
class PeriodMetrics:
    start: str
    end: str
    days: int
    observations: int
    coverage: float
    ic_mean: float
    ic_std: float
    icir: float
    icir_ann: float
    hit_rate: float
    gross_return_mean: float
    gross_return_annual: float
    transaction_cost_mean: float
    transaction_cost_annual: float
    net_return_mean: float
    net_return_annual: float
    turnover: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FactorResult:
    spec: FactorSpec
    direction: int
    score: float
    accepted: bool
    reason: str
    train: PeriodMetrics
    valid: PeriodMetrics
    test: PeriodMetrics
    duplicate_of: str | None = None
    max_correlation: float | None = None

    @property
    def oriented_formula(self) -> str:
        if self.direction < 0:
            return f"-1 * ({self.spec.formula})"
        return self.spec.formula

    def to_dict(self) -> dict:
        return {
            "name": self.spec.name,
            "family": self.spec.family,
            "window": self.spec.window,
            "formula": self.spec.formula,
            "oriented_formula": self.oriented_formula,
            "direction": self.direction,
            "complexity": self.spec.complexity,
            "neutralized": self.spec.neutralized,
            "score": self.score,
            "accepted": self.accepted,
            "reason": self.reason,
            "duplicate_of": self.duplicate_of,
            "max_correlation": self.max_correlation,
            "train": self.train.to_dict(),
            "valid": self.valid.to_dict(),
            "test": self.test.to_dict(),
        }



def calculate_execution_returns(
    panel: pd.DataFrame,
    entry_delay: int = 1,
    exit_mode: str = "next_open",
) -> pd.Series:
    """Return the tradable return after a close-time signal.

    Signal at close t -> entry at open t+entry_delay.
    Exit at t+entry_delay+1 open or close.
    """
    if entry_delay < 1:
        raise ValueError("entry_delay must be at least 1.")
    if exit_mode not in {"next_open", "next_close"}:
        raise ValueError("exit_mode must be 'next_open' or 'next_close'.")

    grouped = panel.groupby(level="instrument", group_keys=False)
    entry_price = panel["open"].groupby(level="instrument", group_keys=False).shift(-entry_delay)
    exit_series = panel["open"] if exit_mode == "next_open" else panel["close"]
    exit_price = exit_series.groupby(level="instrument", group_keys=False).shift(-(entry_delay + 1))
    return (exit_price / entry_price - 1.0).rename("execution_return")

def split_dates(panel: pd.DataFrame, config: EvaluationConfig) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    dates = pd.DatetimeIndex(panel.index.get_level_values("date").unique()).sort_values()
    if len(dates) < 30:
        raise ValueError("At least 30 trading dates are required for walk-forward evaluation.")
    train_end_idx = max(1, int(len(dates) * config.train_ratio) - 1)
    valid_end_idx = max(train_end_idx + 1, int(len(dates) * (config.train_ratio + config.valid_ratio)) - 1)
    valid_end_idx = min(valid_end_idx, len(dates) - 2)
    return dates[0], dates[train_end_idx], dates[train_end_idx + 1], dates[valid_end_idx]


def _date_mask(index: pd.MultiIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    dates = index.get_level_values("date")
    return (dates >= start) & (dates <= end)


def _rank_ic(frame: pd.DataFrame) -> pd.Series:
    values: dict[pd.Timestamp, float] = {}
    for date, group in frame.groupby(level="date", sort=True):
        clean = group[["factor", "target"]].dropna()
        if len(clean) < 5 or clean["factor"].nunique() < 3 or clean["target"].nunique() < 3:
            continue
        rf = clean["factor"].rank(method="average")
        rt = clean["target"].rank(method="average")
        corr = rf.corr(rt)
        if pd.notna(corr):
            values[date] = float(corr)
    return pd.Series(values, dtype=float).sort_index()


def _period_metrics(
    factor: pd.Series,
    target: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    config: EvaluationConfig,
) -> PeriodMetrics:
    frame = pd.DataFrame({"factor": factor, "target": target})
    frame = frame.loc[_date_mask(frame.index, start, end)]
    valid_rows = frame.dropna().shape[0]
    total_rows = max(1, len(frame))
    coverage = valid_rows / total_rows
    ic = _rank_ic(frame)
    if ic.empty:
        return PeriodMetrics(
            str(start.date()),
            str(end.date()),
            0,
            valid_rows,
            coverage,
            *([float("nan")] * 12),
        )

    ic_mean = float(ic.mean())
    ic_std = float(ic.std(ddof=1)) if len(ic) > 1 else float("nan")
    icir = ic_mean / ic_std if pd.notna(ic_std) and ic_std > 0 else float("nan")
    icir_ann = icir * np.sqrt(252) if pd.notna(icir) else float("nan")
    hit_rate = float((ic > 0).mean())

    gross_returns: list[float] = []
    net_returns: list[float] = []
    transaction_costs: list[float] = []
    turnovers: list[float] = []
    previous_weights: dict[str, float] | None = None
    clean = frame.dropna()

    def one_way_turnover(
        previous: dict[str, float] | None,
        current: dict[str, float],
    ) -> float:
        if previous is None:
            return 1.0
        keys = set(previous) | set(current)
        return 0.5 * sum(abs(current.get(key, 0.0) - previous.get(key, 0.0)) for key in keys)

    for _, group in clean.groupby(level="date", sort=True):
        if len(group) < 5:
            continue
        pct_rank = group["factor"].rank(method="first", pct=True)
        selected = group.loc[pct_rank > 1.0 - config.quantile]
        if selected.empty:
            continue
        instruments = selected.index.get_level_values("instrument")
        weight = 1.0 / len(instruments)
        current_weights = {str(instrument): weight for instrument in instruments}
        turnover = one_way_turnover(previous_weights, current_weights)
        traded_fraction = 1.0 if previous_weights is None else 2.0 * turnover
        transaction_cost = config.fee_rate * traded_fraction
        gross_return = float(selected["target"].mean())
        gross_returns.append(gross_return)
        transaction_costs.append(transaction_cost)
        net_returns.append(gross_return - transaction_cost)
        turnovers.append(turnover)
        previous_weights = current_weights

    gross_mean = float(np.mean(gross_returns)) if gross_returns else float("nan")
    net_mean = float(np.mean(net_returns)) if net_returns else float("nan")
    cost_mean = float(np.mean(transaction_costs)) if transaction_costs else float("nan")
    turnover_mean = float(np.mean(turnovers)) if turnovers else float("nan")
    return PeriodMetrics(
        str(start.date()),
        str(end.date()),
        int(len(ic)),
        valid_rows,
        coverage,
        ic_mean,
        ic_std,
        icir,
        icir_ann,
        hit_rate,
        gross_mean,
        gross_mean * 252 if pd.notna(gross_mean) else float("nan"),
        cost_mean,
        cost_mean * 252 if pd.notna(cost_mean) else float("nan"),
        net_mean,
        net_mean * 252 if pd.notna(net_mean) else float("nan"),
        turnover_mean,
    )

def evaluate_factor(
    panel: pd.DataFrame,
    spec: FactorSpec,
    config: EvaluationConfig | None = None,
) -> tuple[FactorResult, pd.Series]:
    config = config or EvaluationConfig()
    factor = compute_factor(panel, spec)
    target = calculate_execution_returns(panel, config.entry_delay, config.exit_mode)
    train_start, train_end, valid_start, valid_end = split_dates(panel, config)
    test_start = valid_end + pd.offsets.BDay(1)

    raw_train = _period_metrics(factor, target, train_start, train_end, config)
    direction = -1 if pd.notna(raw_train.ic_mean) and raw_train.ic_mean < 0 else 1
    oriented = factor * direction

    train = _period_metrics(oriented, target, train_start, train_end, config)
    valid = _period_metrics(oriented, target, valid_start, valid_end, config)
    test = _period_metrics(oriented, target, test_start, target.index.get_level_values("date").max(), config)

    stable_ic = min(train.ic_mean, valid.ic_mean)
    score = (
        (stable_ic if pd.notna(stable_ic) else -999.0)
        + 0.15 * (train.ic_mean if pd.notna(train.ic_mean) else -999.0)
        + 0.01 * (valid.icir_ann if pd.notna(valid.icir_ann) else 0.0)
        + 0.05 * (valid.net_return_annual if pd.notna(valid.net_return_annual) else 0.0)
        - 0.005 * (valid.turnover if pd.notna(valid.turnover) else 0.0)
        - 0.001 * spec.complexity
    )

    failures: list[str] = []
    if train.days < config.min_ic_days:
        failures.append("训练期有效 IC 天数不足")
    if valid.days < config.min_ic_days:
        failures.append("验证期有效 IC 天数不足")
    if not pd.notna(train.ic_mean) or train.ic_mean < 0.005:
        failures.append("训练期 IC 偏弱")
    if not pd.notna(valid.ic_mean) or valid.ic_mean < 0.005:
        failures.append("验证期 IC 偏弱")
    if not pd.notna(valid.hit_rate) or valid.hit_rate < 0.52:
        failures.append("验证期 IC 胜率不足")
    if valid.coverage < config.min_coverage:
        failures.append("有效覆盖不足")
    accepted = not failures
    reason = "通过训练期与验证期筛选" if accepted else "；".join(failures)

    return (
        FactorResult(
            spec=spec,
            direction=direction,
            score=float(score),
            accepted=accepted,
            reason=reason,
            train=train,
            valid=valid,
            test=test,
        ),
        oriented,
    )
