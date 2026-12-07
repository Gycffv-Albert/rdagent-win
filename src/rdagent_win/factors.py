from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


WINDOWS = (3, 5, 10, 20, 40)
FAMILY_RATIONALE = {
    "momentum": "价格趋势或短期反转可能延续到下一期收益。",
    "volatility": "低波动或高波动状态可能对应不同的横截面风险溢价。",
    "volume_shock": "异常成交量可能反映信息扩散、关注度或流动性冲击。",
    "ma_gap": "价格偏离均线可能度量趋势强度或短期均值回归压力。",
    "range": "日内振幅刻画不确定性与交易拥挤程度。",
    "close_location": "收盘价在日内区间中的位置可能反映尾盘资金方向。",
    "overnight_gap": "隔夜跳空可能反映信息到达和投资者情绪。",
    "intraday_return": "日内收益可能包含知情交易或流动性需求信息。",
    "amihud": "非流动性冲击可能带来风险补偿或短期价格压力。",
    "volume_momentum": "成交量变化可能领先于价格趋势。",
    "price_volume_corr": "价量协同关系可能区分趋势确认与虚假突破。",
    "high_low_breakout": "接近阶段高点的价格可能反映突破或拥挤状态。",
}
COMPLEXITY = {
    "momentum": 1,
    "volatility": 1,
    "volume_shock": 1,
    "ma_gap": 1,
    "range": 1,
    "close_location": 1,
    "overnight_gap": 2,
    "intraday_return": 2,
    "amihud": 2,
    "volume_momentum": 2,
    "price_volume_corr": 3,
    "high_low_breakout": 2,
}


@dataclass(frozen=True)
class FactorSpec:
    family: str
    window: int
    name: str
    formula: str
    rationale: str
    complexity: int

    @property
    def signature(self) -> str:
        return f"{self.family}:{self.window}"


def _rolling_stat(series: pd.Series, window: int, stat: str) -> pd.Series:
    min_periods = max(2, window // 2)
    return series.groupby(level="instrument", group_keys=False).transform(
        lambda s: getattr(s.rolling(window, min_periods=min_periods), stat)()
    )


def _rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return _rolling_stat(series, window, "mean")


def _returns(panel: pd.DataFrame) -> pd.Series:
    return panel["close"].groupby(level="instrument", group_keys=False).pct_change(fill_method=None)


def build_candidate_catalog(windows: tuple[int, ...] = WINDOWS) -> list[FactorSpec]:
    builders = {
        "momentum": ("mom", lambda w: f"close / close.shift({w}) - 1"),
        "volatility": ("vol", lambda w: f"rolling_std(return, {w})"),
        "volume_shock": ("vshock", lambda w: f"volume / rolling_mean(volume, {w}) - 1"),
        "ma_gap": ("magap", lambda w: f"close / rolling_mean(close, {w}) - 1"),
        "range": ("range", lambda w: f"rolling_mean((high - low) / close, {w})"),
        "close_location": ("clloc", lambda w: f"rolling_mean((close - low) / (high - low), {w})"),
        "overnight_gap": ("gap", lambda w: f"rolling_mean(open / close.shift(1) - 1, {w})"),
        "intraday_return": ("intra", lambda w: f"rolling_mean(close / open - 1, {w})"),
        "amihud": ("amihud", lambda w: f"rolling_mean(abs(return) / amount, {w})"),
        "volume_momentum": ("vmom", lambda w: f"volume / volume.shift({w}) - 1"),
        "price_volume_corr": ("pvc", lambda w: f"rolling_corr(return, volume.pct_change(), {w})"),
        "high_low_breakout": ("breakout", lambda w: f"close / rolling_max(high, {w}) - 1"),
    }
    catalog: list[FactorSpec] = []
    for family, (prefix, formula_fn) in builders.items():
        for window in windows:
            catalog.append(
                FactorSpec(
                    family=family,
                    window=window,
                    name=f"{prefix}_{window}",
                    formula=formula_fn(window),
                    rationale=FAMILY_RATIONALE[family],
                    complexity=COMPLEXITY[family],
                )
            )
    return catalog


def compute_factor(panel: pd.DataFrame, spec: FactorSpec) -> pd.Series:
    """Compute a factor without executing user-provided code."""
    close = panel["close"]
    volume = panel["volume"].replace(0, np.nan)
    amount = panel["amount"].replace(0, np.nan)
    ret = _returns(panel)
    w = spec.window

    if spec.family == "momentum":
        values = close.groupby(level="instrument", group_keys=False).pct_change(w, fill_method=None)
    elif spec.family == "volatility":
        values = ret.groupby(level="instrument", group_keys=False).transform(
            lambda s: s.rolling(w, min_periods=max(2, w // 2)).std()
        )
    elif spec.family == "volume_shock":
        values = volume / _rolling_mean(volume, w) - 1.0
    elif spec.family == "ma_gap":
        values = close / _rolling_mean(close, w) - 1.0
    elif spec.family == "range":
        values = _rolling_mean((panel["high"] - panel["low"]) / close, w)
    elif spec.family == "close_location":
        span = (panel["high"] - panel["low"]).replace(0, np.nan)
        values = _rolling_mean((close - panel["low"]) / span - 0.5, w)
    elif spec.family == "overnight_gap":
        gap = panel["open"] / close.groupby(level="instrument", group_keys=False).shift(1) - 1.0
        values = _rolling_mean(gap, w)
    elif spec.family == "intraday_return":
        values = _rolling_mean(close / panel["open"].replace(0, np.nan) - 1.0, w)
    elif spec.family == "amihud":
        illiq = np.log1p(ret.abs() / amount * 1e9)
        values = _rolling_mean(illiq, w)
    elif spec.family == "volume_momentum":
        values = volume.groupby(level="instrument", group_keys=False).pct_change(w, fill_method=None)
    elif spec.family == "price_volume_corr":
        dvol = volume.groupby(level="instrument", group_keys=False).pct_change(fill_method=None)
        values = pd.Series(index=panel.index, dtype=float, name=spec.name)
        for _, idx in panel.groupby(level="instrument").groups.items():
            local_ret = ret.loc[idx]
            local_dvol = dvol.loc[idx]
            values.loc[idx] = local_ret.rolling(w, min_periods=max(3, w // 2)).corr(local_dvol)
    elif spec.family == "high_low_breakout":
        rolling_high = _rolling_stat(panel["high"], w, "max")
        values = close / rolling_high - 1.0
    else:
        raise ValueError(f"Unknown factor family: {spec.family}")

    values = pd.Series(values, index=panel.index, name=spec.name, dtype=float)
    return values.replace([np.inf, -np.inf], np.nan)
