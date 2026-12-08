from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import pandas as pd

from .dedup import FactorDeduplicator
from .evaluation import EvaluationConfig, FactorResult, calculate_execution_returns, evaluate_factor, split_dates
from .factors import FactorSpec, compute_factor
from .proposal import DeterministicProposalStrategy


class ProposalStrategy(Protocol):
    def propose(self, batch_size: int, history: list[FactorResult]) -> list[FactorSpec]: ...


@dataclass(frozen=True)
class AgentConfig:
    rounds: int = 6
    batch_size: int = 8
    top_n: int = 10
    horizon: int = 1
    train_ratio: float = 0.60
    valid_ratio: float = 0.20
    min_coverage: float = 0.60
    quantile: float = 0.20
    min_ic_days: int = 10
    include_neutralized: bool = False
    generator: str = "template"
    dedup_threshold: float = 0.95
    enable_dedup: bool = True
    fee_rate: float = 0.0001
    entry_delay: int = 1
    exit_mode: str = "next_open"


def _fmt(value: float, digits: int = 4) -> str:
    if value != value:
        return "NA"
    return f"{value:.{digits}f}"


def _flatten_result(item: FactorResult) -> dict:
    return {
        "name": item.spec.name,
        "family": item.spec.family,
        "window": item.spec.window,
        "formula": item.spec.formula,
        "oriented_formula": item.oriented_formula,
        "direction": item.direction,
        "complexity": item.spec.complexity,
        "neutralized": item.spec.neutralized,
        "score": item.score,
        "accepted": item.accepted,
        "reason": item.reason,
        "duplicate_of": item.duplicate_of,
        "max_correlation": item.max_correlation,
        "train_ic": item.train.ic_mean,
        "train_icir_ann": item.train.icir_ann,
        "train_gross_return_annual": item.train.gross_return_annual,
        "train_cost_annual": item.train.transaction_cost_annual,
        "train_net_return_annual": item.train.net_return_annual,
        "valid_ic": item.valid.ic_mean,
        "valid_icir_ann": item.valid.icir_ann,
        "valid_hit_rate": item.valid.hit_rate,
        "valid_gross_return_annual": item.valid.gross_return_annual,
        "valid_cost_annual": item.valid.transaction_cost_annual,
        "valid_net_return_annual": item.valid.net_return_annual,
        "valid_turnover": item.valid.turnover,
        "valid_coverage": item.valid.coverage,
        "test_ic": item.test.ic_mean,
        "test_icir_ann": item.test.icir_ann,
        "test_gross_return_annual": item.test.gross_return_annual,
        "test_cost_annual": item.test.transaction_cost_annual,
        "test_net_return_annual": item.test.net_return_annual,
        "test_hit_rate": item.test.hit_rate,
        "test_turnover": item.test.turnover,
        "test_coverage": item.test.coverage,
    }


def _result_payload(item: FactorResult) -> dict:
    return item.to_dict()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _build_summary(
    panel: pd.DataFrame,
    config: AgentConfig,
    history: list[FactorResult],
    data_source: str,
) -> str:
    ranked = sorted(history, key=lambda item: item.score, reverse=True)
    accepted = [item for item in ranked if item.accepted]
    best_by_family: dict[str, FactorResult] = {}
    for item in ranked:
        best_by_family.setdefault(item.spec.family, item)

    dates = panel.index.get_level_values("date")
    instruments = panel.index.get_level_values("instrument")
    lines = [
        "# RD-Agent-Win 因子挖掘报告",
        "",
        f"- 数据源：`{data_source}`",
        f"- 日期范围：{dates.min().date()} 至 {dates.max().date()}",
        f"- 标的数量：{instruments.nunique()}",
        f"- 面板行数：{len(panel)}",
        f"- 测试轮数：{config.rounds}",
        f"- 每轮候选数：{config.batch_size}",
        f"- 候选因子总数：{len(history)}",
        f"- 通过筛选因子数：{len(accepted)}",
        f"- 单边手续费率：{config.fee_rate:.6f}",
        "- 策略：仅做多",
        f"- 执行：收盘后信号，T+1 开盘买入，T+2 {('开盘' if config.exit_mode == 'next_open' else '收盘')}卖出",
        "",
        "## Top 因子",
        "",
        "| 排名 | 因子 | 中性化 | 去重 | 方向 | 训练IC | 验证IC | 测试IC | 验证ICIR(年化) | 验证毛收益 | 验证费用 | 验证净收益 | 换手 | 得分 | 通过 |",
        "|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for rank, item in enumerate(ranked[: config.top_n], start=1):
        lines.append(
            "| {rank} | {name} | {neutralized} | {dedup} | {direction} | {train_ic} | {valid_ic} | {test_ic} | {icir} | {gross_ls} | {cost} | {net_ls} | {turnover} | {score} | {accepted} |".format(
                rank=rank,
                name=item.spec.name,
                neutralized="是" if item.spec.neutralized else "否",
                dedup="重复" if item.duplicate_of else "唯一",
                direction=item.direction,
                train_ic=_fmt(item.train.ic_mean),
                valid_ic=_fmt(item.valid.ic_mean),
                test_ic=_fmt(item.test.ic_mean),
                icir=_fmt(item.valid.icir_ann, 2),
                gross_ls=_fmt(item.valid.gross_return_annual, 2),
                cost=_fmt(item.valid.transaction_cost_annual, 2),
                net_ls=_fmt(item.valid.net_return_annual, 2),
                turnover=_fmt(item.valid.turnover, 2),
                score=_fmt(item.score),
                accepted="是" if item.accepted else "否",
            )
        )

    lines.extend(["", "## 因子定义", ""])
    for item in ranked[: min(10, len(ranked))]:
        lines.extend(
            [
                f"### {item.spec.name}",
                "",
                f"- 家族：`{item.spec.family}`",
                f"- 中性化：{'是' if item.spec.neutralized else '否'}",
                f"- 原始公式：`{item.spec.formula}`",
                f"- 方向调整：`{item.oriented_formula}`",
                f"- 研究逻辑：{item.spec.rationale}",
                f"- 筛选结论：{item.reason}",
                "",
            ]
        )

    lines.extend(
        [
            "## 家族表现",
            "",
            "| 家族 | 最佳因子 | 最佳得分 | 验证IC |",
            "|---|---|---:|---:|",
        ]
    )
    for family, item in sorted(best_by_family.items(), key=lambda pair: pair[1].score, reverse=True):
        lines.append(
            f"| {family} | {item.spec.name} | {_fmt(item.score)} | {_fmt(item.valid.ic_mean)} |"
        )

    lines.extend(
        [
            "",
            "## 重要说明",
            "",
            "- 测试集结果只用于报告，不参与候选排序和筛选。",
            "- 当前实现使用安全 DSL 和固定模板，不执行任意 Python 代码。",
            "- 结果来自日频截面的只做多简化评估，不等同于可交易策略。",
            "- 实盘前仍需检查交易成本、滑点、容量、行业/市值暴露、数据泄漏和样本外稳定性。",
        ]
    )
    return "\n".join(lines) + "\n"


def run_research(
    panel: pd.DataFrame,
    config: AgentConfig | None = None,
    strategy: ProposalStrategy | None = None,
    output_dir: str | Path | None = None,
    data_source: str = "local-data",
) -> tuple[Path, list[FactorResult]]:
    """Run the Windows-native hypothesis -> experiment -> feedback loop."""
    config = config or AgentConfig()
    if strategy is None:
        if config.generator == "dsl":
            from .generation import MutationProposalStrategy

            strategy = MutationProposalStrategy(include_neutralized=config.include_neutralized)
        else:
            strategy = DeterministicProposalStrategy(include_neutralized=config.include_neutralized)
    eval_config = EvaluationConfig(
        horizon=config.horizon,
        train_ratio=config.train_ratio,
        valid_ratio=config.valid_ratio,
        min_coverage=config.min_coverage,
        quantile=config.quantile,
        min_ic_days=config.min_ic_days,
        fee_rate=config.fee_rate,
        entry_delay=config.entry_delay,
        exit_mode=config.exit_mode,
    )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) if output_dir else Path("runs") / f"factor-agent-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _, _, _, valid_end_date = split_dates(panel, eval_config)
    deduplicator = (
        FactorDeduplicator(panel, threshold=config.dedup_threshold, end_date=valid_end_date)
        if config.enable_dedup
        else None
    )

    history: list[FactorResult] = []
    trace_path = run_dir / "trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as trace_file:
        for round_idx in range(1, config.rounds + 1):
            proposals = strategy.propose(config.batch_size, history)
            if not proposals:
                print("候选因子模板已全部尝试，提前结束。")
                break
            round_results: list[FactorResult] = []
            print(f"\nRound {round_idx}/{config.rounds}: {len(proposals)} candidates")
            for spec in proposals:
                try:
                    result, oriented_factor = evaluate_factor(panel, spec, eval_config)
                except Exception as exc:
                    print(f"  {spec.name:<12} ERROR {type(exc).__name__}: {exc}")
                    continue
                if deduplicator is not None:
                    dedup = deduplicator.check(oriented_factor, result.spec.name)
                    if dedup.duplicate:
                        result.accepted = False
                        result.duplicate_of = dedup.duplicate_of
                        result.max_correlation = dedup.correlation
                        result.reason = result.reason + f"；与 {dedup.duplicate_of} 高度相关({dedup.correlation:.3f})"
                        result.score -= 1.0
                round_results.append(result)
                history.append(result)
                print(
                    "  {name:<12} family={family:<18} trainIC={train:>7} validIC={valid:>7} "
                    "testIC={test:>7} score={score:>7} {status}".format(
                        name=spec.name,
                        family=spec.family,
                        train=_fmt(result.train.ic_mean),
                        valid=_fmt(result.valid.ic_mean),
                        test=_fmt(result.test.ic_mean),
                        score=_fmt(result.score),
                        status="ACCEPT" if result.accepted else "reject",
                    )
                )

            ranked_round = sorted(round_results, key=lambda item: item.score, reverse=True)
            trace_file.write(
                json.dumps(
                    {
                        "round": round_idx,
                        "proposals": [item.signature for item in proposals],
                        "top": [_result_payload(item) for item in ranked_round[: min(5, len(ranked_round))]],
                    },
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )
            trace_file.flush()

    if not history:
        raise RuntimeError("No factor experiment was executed.")

    ranked = sorted(history, key=lambda item: item.score, reverse=True)
    results_df = pd.DataFrame([_flatten_result(item) for item in ranked])
    results_df.to_csv(run_dir / "results.csv", index=False, encoding="utf-8-sig")

    accepted = [item for item in ranked if item.accepted]
    knowledge_items = accepted[:20] if accepted else ranked[:20]
    _write_json(
        run_dir / "knowledge.json",
        {
            "count": len(knowledge_items),
            "items": [_result_payload(item) for item in knowledge_items],
        },
    )
    _write_json(
        run_dir / "config.json",
        {
            "agent": asdict(config),
            "data_source": data_source,
            "panel_rows": len(panel),
            "instruments": int(panel.index.get_level_values("instrument").nunique()),
            "start": str(panel.index.get_level_values("date").min().date()),
            "end": str(panel.index.get_level_values("date").max().date()),
        },
    )

    best = ranked[0]
    best_factor = compute_factor(panel, best.spec) * best.direction
    best_frame = pd.DataFrame(
        {
            "factor": best_factor,
            "execution_return": calculate_execution_returns(panel, config.entry_delay, config.exit_mode),
        }
    )
    best_frame.index.names = ["date", "instrument"]
    best_frame.to_csv(run_dir / "best_factor.csv", encoding="utf-8-sig")

    summary = _build_summary(panel, config, history, data_source)
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")
    return run_dir, ranked
