from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "date": {"date", "datetime", "trade_date", "trading_date", "日期", "交易日期"},
    "instrument": {"instrument", "symbol", "ticker", "code", "证券代码", "股票代码", "标的"},
    "open": {"open", "open_price", "开盘", "开盘价"},
    "high": {"high", "high_price", "最高", "最高价"},
    "low": {"low", "low_price", "最低", "最低价"},
    "close": {"close", "close_price", "收盘", "收盘价"},
    "volume": {"volume", "vol", "成交量"},
    "amount": {"amount", "turnover", "成交额", "成交金额"},
}


def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed: dict[str, str] = {}
    normalized = {str(c).strip(): c for c in df.columns}
    lower_lookup = {str(c).strip().lower(): c for c in df.columns}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            source = normalized.get(alias) or lower_lookup.get(alias.lower())
            if source is not None:
                renamed[source] = canonical
                break
    return df.rename(columns=renamed)


def load_panel(path: str | Path) -> pd.DataFrame:
    """Load and normalize an OHLCV panel from CSV or Parquet."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif suffix in {".csv", ".txt"}:
        df = pd.read_csv(path, encoding="utf-8-sig")
    else:
        raise ValueError("Only CSV and Parquet files are supported.")

    df = _canonicalize_columns(df)
    missing = [c for c in ("date", "instrument", "close") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "open" not in df.columns:
        df["open"] = df["close"]
    if "high" not in df.columns:
        df["high"] = df[["open", "close"]].max(axis=1)
    if "low" not in df.columns:
        df["low"] = df[["open", "close"]].min(axis=1)
    if "volume" not in df.columns:
        df["volume"] = 1.0
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"]

    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)
    df = df.dropna(subset=["date", "instrument", "close"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(["date", "instrument"], keep="last")
    df = df.sort_values(["date", "instrument"]).set_index(["date", "instrument"])
    keep = ["open", "high", "low", "close", "volume", "amount"]
    df = df[keep]
    if len(df) == 0:
        raise ValueError("No valid rows remain after data cleaning.")
    if df.index.get_level_values("instrument").nunique() < 2:
        raise ValueError("Cross-sectional factor evaluation requires at least two instruments.")
    return df


def generate_demo_panel(
    n_instruments: int = 40,
    n_periods: int = 520,
    seed: int = 2026,
    end_date: str = "2025-12-31",
) -> pd.DataFrame:
    """Generate a deterministic synthetic OHLCV panel for an offline demo."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=n_periods)
    instruments = [f"S{i:03d}" for i in range(n_instruments)]

    signal = np.zeros((n_periods, n_instruments), dtype=float)
    for t in range(1, n_periods):
        signal[t] = 0.90 * signal[t - 1] + rng.normal(0.0, 1.0, n_instruments)

    returns = np.zeros((n_periods, n_instruments), dtype=float)
    noise = rng.normal(0.0, 0.012, (n_periods, n_instruments))
    for t in range(1, n_periods):
        prev_ret = returns[t - 1] if t >= 2 else 0.0
        returns[t] = 0.0045 * signal[t - 1] - 0.06 * prev_ret + noise[t]

    base_volume = rng.uniform(2e6, 2e7, n_instruments)
    volume_noise = rng.normal(0.0, 0.25, (n_periods, n_instruments))
    volume = base_volume[None, :] * np.exp(0.75 * signal + volume_noise)

    close = 100.0 * np.exp(np.cumsum(returns, axis=0))
    prev_close = np.vstack([close[:1], close[:-1]])
    gap = rng.normal(0.0, 0.0025, (n_periods, n_instruments))
    open_price = prev_close * np.exp(gap)
    hi_spread = np.abs(rng.normal(0.0, 0.004, (n_periods, n_instruments)))
    lo_spread = np.abs(rng.normal(0.0, 0.004, (n_periods, n_instruments)))
    high = np.maximum(open_price, close) * (1.0 + hi_spread)
    low = np.minimum(open_price, close) * (1.0 - lo_spread)

    rows = []
    for j, instrument in enumerate(instruments):
        frame = pd.DataFrame(
            {
                "date": dates,
                "instrument": instrument,
                "open": open_price[:, j],
                "high": high[:, j],
                "low": low[:, j],
                "close": close[:, j],
                "volume": volume[:, j],
                "amount": volume[:, j] * close[:, j],
            }
        )
        rows.append(frame)
    panel = pd.concat(rows, ignore_index=True)
    return panel.sort_values(["date", "instrument"]).reset_index(drop=True)
