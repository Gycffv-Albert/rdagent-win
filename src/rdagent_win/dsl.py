from __future__ import annotations

import ast
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd


VARIABLE_NAMES = {
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover",
    "float_mv",
    "market_cap_rank",
    "pb",
    "ret",
}
FUNCTION_ARITY: dict[str, tuple[int, int]] = {
    "abs": (1, 1),
    "sign": (1, 1),
    "log": (1, 1),
    "sqrt": (1, 1),
    "exp": (1, 1),
    "clip": (3, 3),
    "where": (3, 3),
    "min": (2, 2),
    "max": (2, 2),
    "shift": (2, 2),
    "delay": (2, 2),
    "delta": (2, 2),
    "ts_delta": (2, 2),
    "ts_mean": (2, 2),
    "ts_std": (2, 2),
    "ts_sum": (2, 2),
    "ts_min": (2, 2),
    "ts_max": (2, 2),
    "ts_rank": (2, 2),
    "ts_skew": (2, 2),
    "ts_kurt": (2, 2),
    "ts_corr": (3, 3),
    "ts_cov": (3, 3),
    "decay_linear": (2, 2),
    "cs_rank": (1, 1),
    "cs_zscore": (1, 1),
    "cs_demean": (1, 1),
    "neutralize": (1, 1),
}
MUTABLE_TIME_UNARY = {
    "ts_mean",
    "ts_std",
    "ts_sum",
    "ts_min",
    "ts_max",
    "ts_rank",
    "ts_skew",
    "ts_kurt",
}
MUTABLE_TIME_BINARY = {"ts_corr", "ts_cov"}
MUTABLE_CROSS_SECTION = {"cs_rank", "cs_zscore", "cs_demean"}
MUTABLE_WINDOWS = (3, 5, 10, 20, 40, 60)


def parse_expression(expression: str) -> ast.Expression:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc}") from exc
    _validate_node(tree)
    return tree


def _validate_node(node: ast.AST) -> None:
    if isinstance(node, ast.Expression):
        _validate_node(node.body)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed.")
        return
    if isinstance(node, ast.Name):
        if node.id not in VARIABLE_NAMES:
            raise ValueError(f"Unknown variable: {node.id}")
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise ValueError("Unsupported binary operator.")
        _validate_node(node.left)
        _validate_node(node.right)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError("Unsupported unary operator.")
        _validate_node(node.operand)
        return
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Only single comparisons are allowed.")
        if not isinstance(node.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)):
            raise ValueError("Unsupported comparison operator.")
        _validate_node(node.left)
        _validate_node(node.comparators[0])
        return
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise ValueError("Only and/or boolean operators are allowed.")
        for value in node.values:
            _validate_node(value)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only whitelisted function calls are allowed.")
        name = node.func.id
        if name not in FUNCTION_ARITY:
            raise ValueError(f"Unknown function: {name}")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed.")
        min_args, max_args = FUNCTION_ARITY[name]
        if not min_args <= len(node.args) <= max_args:
            raise ValueError(f"Function {name} expects {min_args}..{max_args} arguments.")
        for arg in node.args:
            _validate_node(arg)
        return
    raise ValueError(f"Unsupported syntax node: {type(node).__name__}")


def canonicalize_expression(expression: str) -> str:
    tree = parse_expression(expression)
    return ast.unparse(tree)


def expression_hash(expression: str) -> str:
    canonical = canonicalize_expression(expression)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


class SafeExpressionEvaluator:
    def __init__(self, panel: pd.DataFrame) -> None:
        self.panel = panel
        self.variables = {
            "open": panel["open"],
            "high": panel["high"],
            "low": panel["low"],
            "close": panel["close"],
            "volume": panel["volume"],
            "amount": panel["amount"],
            "turnover": panel.get("turnover", pd.Series(np.nan, index=panel.index)),
            "float_mv": panel.get("float_mv", pd.Series(np.nan, index=panel.index)),
            "market_cap_rank": panel.get("market_cap_rank", pd.Series(np.nan, index=panel.index)),
            "pb": panel.get("pb", pd.Series(np.nan, index=panel.index)),
            "ret": panel["close"].groupby(level="instrument", group_keys=False).pct_change(fill_method=None),
        }
        self.functions: dict[str, Callable[..., Any]] = {
            "abs": abs,
            "sign": np.sign,
            "log": lambda x: np.log(x.where(x > 0)) if isinstance(x, pd.Series) else (np.log(x) if x > 0 else np.nan),
            "sqrt": lambda x: np.sqrt(x.where(x >= 0)) if isinstance(x, pd.Series) else (np.sqrt(x) if x >= 0 else np.nan),
            "exp": np.exp,
            "clip": lambda x, lo, hi: x.clip(lo, hi),
            "where": self._where,
            "min": lambda x, y: np.minimum(x, y),
            "max": lambda x, y: np.maximum(x, y),
            "shift": self._shift,
            "delay": self._shift,
            "delta": self._delta,
            "ts_delta": self._delta,
            "ts_mean": lambda x, w: self._rolling(x, w, "mean"),
            "ts_std": lambda x, w: self._rolling(x, w, "std"),
            "ts_sum": lambda x, w: self._rolling(x, w, "sum"),
            "ts_min": lambda x, w: self._rolling(x, w, "min"),
            "ts_max": lambda x, w: self._rolling(x, w, "max"),
            "ts_rank": self._ts_rank,
            "ts_skew": lambda x, w: self._rolling(x, w, "skew"),
            "ts_kurt": lambda x, w: self._rolling(x, w, "kurt"),
            "ts_corr": self._ts_corr,
            "ts_cov": self._ts_cov,
            "decay_linear": self._decay_linear,
            "cs_rank": self._cs_rank,
            "cs_zscore": self._cs_zscore,
            "cs_demean": self._cs_demean,
            "neutralize": self._neutralize,
        }

    def evaluate(self, expression: str) -> pd.Series:
        tree = parse_expression(expression)
        value = self._eval(tree.body)
        if np.isscalar(value):
            value = pd.Series(float(value), index=self.panel.index, dtype=float)
        if not isinstance(value, pd.Series):
            raise ValueError("Expression did not evaluate to a factor Series.")
        result = pd.Series(value, index=self.panel.index, dtype=float, name=expression)
        return result.replace([np.inf, -np.inf], np.nan)

    def _eval(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return self.variables[node.id]
        if isinstance(node, ast.BinOp):
            left = self._eval(node.left)
            right = self._eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right.replace(0, np.nan) if isinstance(right, pd.Series) else left / right
            if isinstance(node.op, ast.Pow):
                return left**right
        if isinstance(node, ast.UnaryOp):
            value = self._eval(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.Compare):
            left = self._eval(node.left)
            right = self._eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
        if isinstance(node, ast.BoolOp):
            values = [self._eval(value) for value in node.values]
            result = values[0]
            for value in values[1:]:
                result = (result & value) if isinstance(node.op, ast.And) else (result | value)
            return result
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            name = node.func.id
            args = [self._eval(arg) for arg in node.args]
            if name in {"shift", "delay", "delta", "ts_delta", "ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_rank", "ts_skew", "ts_kurt", "decay_linear"}:
                args[1] = int(args[1])
            if name in {"ts_corr", "ts_cov"}:
                args[2] = int(args[2])
            return self.functions[name](*args)
        raise ValueError(f"Unsupported syntax node: {type(node).__name__}")

    def _shift(self, series: pd.Series, periods: int) -> pd.Series:
        return series.groupby(level="instrument", group_keys=False).shift(periods)

    def _delta(self, series: pd.Series, periods: int) -> pd.Series:
        return series - self._shift(series, periods)

    def _rolling(self, series: pd.Series, window: int, stat: str) -> pd.Series:
        min_periods = max(2, window // 2)
        return series.groupby(level="instrument", group_keys=False).transform(
            lambda s: getattr(s.rolling(window, min_periods=min_periods), stat)()
        )

    def _ts_rank(self, series: pd.Series, window: int) -> pd.Series:
        min_periods = max(2, window // 2)

        def last_rank(values: pd.Series) -> float:
            if len(values) < 2 or pd.isna(values.iloc[-1]):
                return np.nan
            return float(values.rank(pct=True).iloc[-1] - 0.5)

        return series.groupby(level="instrument", group_keys=False).transform(
            lambda s: s.rolling(window, min_periods=min_periods).apply(last_rank, raw=False)
        )

    def _ts_corr(self, left: pd.Series, right: pd.Series, window: int) -> pd.Series:
        return self._rolling_pair(left, right, window, "corr")

    def _ts_cov(self, left: pd.Series, right: pd.Series, window: int) -> pd.Series:
        return self._rolling_pair(left, right, window, "cov")

    def _rolling_pair(self, left: pd.Series, right: pd.Series, window: int, stat: str) -> pd.Series:
        result = pd.Series(np.nan, index=self.panel.index, dtype=float)
        for _, index in self.panel.groupby(level="instrument").groups.items():
            local_left = left.loc[index]
            local_right = right.loc[index]
            rolling = local_left.rolling(window, min_periods=max(3, window // 2))
            result.loc[index] = rolling.corr(local_right) if stat == "corr" else rolling.cov(local_right)
        return result

    def _decay_linear(self, series: pd.Series, window: int) -> pd.Series:
        weights = np.arange(1, window + 1, dtype=float)
        weights /= weights.sum()
        return series.groupby(level="instrument", group_keys=False).transform(
            lambda s: s.rolling(window, min_periods=max(2, window // 2)).apply(
                lambda x: float(np.dot(x, weights[-len(x) :])), raw=True
            )
        )

    def _cs_rank(self, series: pd.Series) -> pd.Series:
        return series.groupby(level="date").rank(method="average", pct=True) - 0.5

    def _cs_zscore(self, series: pd.Series) -> pd.Series:
        def zscore(values: pd.Series) -> pd.Series:
            std = values.std(ddof=0)
            return (values - values.mean()) / std if std and pd.notna(std) else values * np.nan
        return series.groupby(level="date").transform(zscore)

    def _cs_demean(self, series: pd.Series) -> pd.Series:
        return series.groupby(level="date").transform(lambda values: values - values.mean())

    def _where(self, condition: Any, if_true: Any, if_false: Any) -> pd.Series:
        condition = pd.Series(condition, index=self.panel.index) if np.isscalar(condition) else condition
        true_series = pd.Series(if_true, index=self.panel.index) if np.isscalar(if_true) else if_true
        false_series = pd.Series(if_false, index=self.panel.index) if np.isscalar(if_false) else if_false
        return pd.Series(np.where(condition, true_series, false_series), index=self.panel.index)

    def _neutralize(self, series: pd.Series) -> pd.Series:
        size = np.log(self.variables["float_mv"].replace(0, np.nan))
        liquidity = np.log1p(self.variables["amount"].replace(0, np.nan))
        residual = pd.Series(np.nan, index=self.panel.index, dtype=float)
        for _, index in self.panel.groupby(level="date").groups.items():
            y = series.loc[index].to_numpy(dtype=float)
            s = size.loc[index].to_numpy(dtype=float)
            liq = liquidity.loc[index].to_numpy(dtype=float)
            valid = np.isfinite(y) & np.isfinite(s) & np.isfinite(liq)
            if int(valid.sum()) < 10:
                continue
            s_clean = s[valid]
            liq_clean = liq[valid]
            s_std = float(np.std(s_clean))
            liq_std = float(np.std(liq_clean))
            if s_std <= 0 or liq_std <= 0:
                continue
            design = np.column_stack(
                [
                    np.ones(int(valid.sum())),
                    (s_clean - float(np.mean(s_clean))) / s_std,
                    (liq_clean - float(np.mean(liq_clean))) / liq_std,
                ]
            )
            target = y[valid]
            coef, *_ = np.linalg.lstsq(design, target, rcond=None)
            values = np.full(len(y), np.nan)
            values[valid] = target - design @ coef
            residual.loc[index] = values
        return residual


def evaluate_expression(panel: pd.DataFrame, expression: str) -> pd.Series:
    return SafeExpressionEvaluator(panel).evaluate(expression)
