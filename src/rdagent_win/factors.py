from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dsl import evaluate_expression, expression_hash


WINDOWS = (3, 5, 10, 20, 40)
FAMILY_RATIONALE = {
    "log_market_cap": "对数流通市值刻画规模风格和小市值风险溢价。",
    "market_cap_rank": "截面市值分位衡量股票在当日的相对规模。",
    "pb_low": "低市净率因子：低 PB 可能对应估值折价和更高的预期收益。",
    "pb_rank": "低 PB 的截面排名，降低行业和量纲差异。",
    "pb_relative": "PB 相对自身历史均值的偏离，衡量历史估值分位。",
    "pb_change": "PB 在窗口内的变化，衡量估值扩张或收缩。",
    "turnover": "换手率衡量交易活跃度和投资者关注度。",
    "turnover_volatility": "换手率波动刻画关注度和交易活跃度的不稳定性。",
    "amount_liquidity": "成交额是日频流动性和交易容量的直接代理。",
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
    "log_market_cap": 1,
    "market_cap_rank": 1,
    "pb_low": 1,
    "pb_rank": 1,
    "pb_relative": 2,
    "pb_change": 1,
    "turnover": 1,
    "turnover_volatility": 2,
    "amount_liquidity": 1,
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
NON_NEUTRALIZABLE_FAMILIES = {
    "log_market_cap",
    "market_cap_rank",
    "turnover",
    "turnover_volatility",
    "amount_liquidity",
}


@dataclass(frozen=True)
class FactorSpec:
    family: str
    window: int
    name: str
    formula: str
    rationale: str
    complexity: int
    neutralized: bool = False

    @property
    def signature(self) -> str:
        mode = "neutralized" if self.neutralized else "raw"
        if self.family == "dsl":
            return f"dsl:{expression_hash(self.formula)}:{mode}"
        return f"{self.family}:{self.window}:{mode}"


def _rolling_stat(series: pd.Series, window: int, stat: str) -> pd.Series:
    min_periods = max(2, window // 2)
    return series.groupby(level="instrument", group_keys=False).transform(
        lambda s: getattr(s.rolling(window, min_periods=min_periods), stat)()
    )


def _rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return _rolling_stat(series, window, "mean")


def _returns(panel: pd.DataFrame) -> pd.Series:
    return panel["close"].groupby(level="instrument", group_keys=False).pct_change(fill_method=None)


def _require_column(panel: pd.DataFrame, column: str, family: str) -> pd.Series:
    if column not in panel.columns:
        raise ValueError(f"Factor family '{family}' requires column '{column}' in the input panel.")
    return panel[column]


def neutralize_factor(panel: pd.DataFrame, factor: pd.Series) -> pd.Series:
    """Cross-sectionally residualize a factor against size and liquidity.

    For each trading date, the factor is regressed on log float market value,
    log amount and an intercept. Only same-day information is used.
    """
    float_mv = _require_column(panel, "float_mv", "neutralization").replace(0, np.nan)
    amount = _require_column(panel, "amount", "neutralization").replace(0, np.nan)
    log_size = np.log(float_mv)
    log_amount = np.log1p(amount)

    residual = pd.Series(np.nan, index=panel.index, dtype=float, name=factor.name)
    for _, index in panel.groupby(level="date").groups.items():
        y = factor.loc[index].to_numpy(dtype=float)
        size = log_size.loc[index].to_numpy(dtype=float)
        liquidity = log_amount.loc[index].to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(size) & np.isfinite(liquidity)
        if int(valid.sum()) < 10:
            continue

        size_clean = size[valid]
        liquidity_clean = liquidity[valid]
        size_std = float(np.std(size_clean))
        liquidity_std = float(np.std(liquidity_clean))
        if size_std <= 0 or liquidity_std <= 0:
            continue

        design = np.column_stack(
            [
                np.ones(int(valid.sum())),
                (size_clean - float(np.mean(size_clean))) / size_std,
                (liquidity_clean - float(np.mean(liquidity_clean))) / liquidity_std,
            ]
        )
        target = y[valid]
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        fitted = design @ coefficients
        values = np.full(len(y), np.nan)
        values[valid] = target - fitted
        residual.loc[index] = values

    return residual.replace([np.inf, -np.inf], np.nan)


def build_candidate_catalog(
    windows: tuple[int, ...] = WINDOWS,
    include_neutralized: bool = False,
) -> list[FactorSpec]:
    builders = {
        "log_market_cap": ("logmv", lambda w: f"rolling_mean(log(float_mv), {w})"),
        "market_cap_rank": ("mvrank", lambda w: f"rolling_mean(cs_pct_rank(float_mv), {w})"),
        "pb_low": ("pblow", lambda w: f"rolling_mean(-log(pb), {w})"),
        "pb_rank": ("pbrank", lambda w: f"rolling_mean(cs_rank(-pb), {w})"),
        "pb_relative": ("pbrel", lambda w: f"-(pb / rolling_mean(pb, {w}) - 1)"),
        "pb_change": ("pbchg", lambda w: f"pb / pb.shift({w}) - 1"),
        "turnover": ("turn", lambda w: f"rolling_mean(turnover, {w})"),
        "turnover_volatility": ("turnvol", lambda w: f"rolling_std(turnover, {w})"),
        "amount_liquidity": ("amtliq", lambda w: f"rolling_mean(log1p(amount), {w})"),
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
            raw_formula = formula_fn(window)
            catalog.append(
                FactorSpec(
                    family=family,
                    window=window,
                    name=f"{prefix}_{window}",
                    formula=raw_formula,
                    rationale=FAMILY_RATIONALE[family],
                    complexity=COMPLEXITY[family],
                )
            )
            if include_neutralized and family not in NON_NEUTRALIZABLE_FAMILIES:
                catalog.append(
                    FactorSpec(
                        family=family,
                        window=window,
                        name=f"{prefix}_{window}_neu",
                        formula=f"neutralize({raw_formula}; size=log(float_mv), liquidity=log1p(amount))",
                        rationale=FAMILY_RATIONALE[family] + " 已对市值和成交额流动性做截面中性化。",
                        complexity=COMPLEXITY[family] + 2,
                        neutralized=True,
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

    if spec.family == "dsl":
        values = evaluate_expression(panel, spec.formula)
    elif spec.family == "log_market_cap":
        float_mv = _require_column(panel, "float_mv", spec.family).replace(0, np.nan)
        values = _rolling_mean(np.log(float_mv), w)
    elif spec.family == "market_cap_rank":
        float_mv = _require_column(panel, "float_mv", spec.family).replace(0, np.nan)
        cross_rank = float_mv.groupby(level="date").rank(method="average", pct=True)
        values = _rolling_mean(cross_rank, w)
    elif spec.family == "pb_low":
        pb = _require_column(panel, "pb", spec.family)
        values = _rolling_mean(-np.log(pb.where(pb > 0)), w)
    elif spec.family == "pb_rank":
        pb = _require_column(panel, "pb", spec.family)
        cross_rank = (-pb.where(pb > 0)).groupby(level="date").rank(method="average", pct=True)
        values = _rolling_mean(cross_rank, w)
    elif spec.family == "pb_relative":
        pb = _require_column(panel, "pb", spec.family).where(lambda x: x > 0)
        baseline = _rolling_mean(pb, w)
        values = -(pb / baseline - 1.0)
    elif spec.family == "pb_change":
        pb = _require_column(panel, "pb", spec.family).where(lambda x: x > 0)
        values = pb.groupby(level="instrument", group_keys=False).pct_change(w, fill_method=None)
    elif spec.family == "turnover":
        turnover = _require_column(panel, "turnover", spec.family)
        values = _rolling_mean(turnover, w)
    elif spec.family == "turnover_volatility":
        turnover = _require_column(panel, "turnover", spec.family)
        values = _rolling_stat(turnover, w, "std")
    elif spec.family == "amount_liquidity":
        values = _rolling_mean(np.log1p(amount), w)
    elif spec.family == "momentum":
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
    values = values.replace([np.inf, -np.inf], np.nan)
    if spec.neutralized:
        values = neutralize_factor(panel, values)
    return values
