from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .agent import AgentConfig, run_research
from .data import generate_demo_panel, load_panel
from .generation import MutationProposalStrategy, create_dsl_llm_strategy
from .proposal import DeterministicProposalStrategy, create_llm_strategy


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _agent_config(args: argparse.Namespace) -> AgentConfig:
    return AgentConfig(
        rounds=args.rounds,
        batch_size=args.batch_size,
        top_n=args.top_n,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        min_coverage=args.min_coverage,
        quantile=args.quantile,
        min_ic_days=args.min_ic_days,
        include_neutralized=args.neutralize,
        generator=args.generator,
        dedup_threshold=args.dedup_threshold,
        fee_rate=args.fee_rate,
        entry_delay=args.entry_delay,
        exit_mode=args.exit_mode,
    )


def _new_output(prefix: str, output: str | None) -> Path:
    if output:
        return Path(output)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("runs") / f"{prefix}-{stamp}"


def _strategy(args: argparse.Namespace):
    if args.generator == "dsl":
        if args.llm:
            strategy = create_dsl_llm_strategy(
                model=args.model,
                provider=args.provider,
                api_base=args.api_base,
                include_neutralized=args.neutralize,
            )
            if strategy is None:
                print("[warning] --llm requested but no API key was found; using DSL mutation mode.")
            return strategy or MutationProposalStrategy(include_neutralized=args.neutralize)
        return MutationProposalStrategy(include_neutralized=args.neutralize)
    if args.llm:
        strategy = create_llm_strategy(
            model=args.model,
            provider=args.provider,
            api_base=args.api_base,
            include_neutralized=args.neutralize,
        )
        if strategy is None:
            print("[warning] --llm requested but no API key was found; using template mode.")
        return strategy or DeterministicProposalStrategy(include_neutralized=args.neutralize)
    return DeterministicProposalStrategy(include_neutralized=args.neutralize)

def _print_finish(output_dir: Path, ranked) -> None:
    best = ranked[0]
    print("\nFinished.")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Best factor: {best.spec.name}")
    print(f"Formula: {best.oriented_formula}")
    print(f"Train IC: {best.train.ic_mean:.4f}" if best.train.ic_mean == best.train.ic_mean else "Train IC: NA")
    print(f"Valid IC: {best.valid.ic_mean:.4f}" if best.valid.ic_mean == best.valid.ic_mean else "Valid IC: NA")
    print(f"Test IC: {best.test.ic_mean:.4f}" if best.test.ic_mean == best.test.ic_mean else "Test IC: NA")
    print(f"Summary: {(output_dir / 'summary.md').resolve()}")


def cmd_generate_data(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel = generate_demo_panel(
        n_instruments=args.instruments,
        n_periods=args.periods,
        seed=args.seed,
        end_date=args.end_date,
    )
    panel.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Generated demo data: {output.resolve()}")
    print(f"Rows: {len(panel)}, instruments: {panel['instrument'].nunique()}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    output_dir = _new_output("demo", args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "demo_ohlcv.csv"
    raw = generate_demo_panel(
        n_instruments=args.instruments,
        n_periods=args.periods,
        seed=args.seed,
        end_date=args.end_date,
    )
    raw.to_csv(data_path, index=False, encoding="utf-8-sig")
    panel = load_panel(data_path)
    result_dir, ranked = run_research(
        panel=panel,
        config=_agent_config(args),
        strategy=_strategy(args),
        output_dir=output_dir,
        data_source=str(data_path),
    )
    _print_finish(result_dir, ranked)
    return 0


def cmd_mine(args: argparse.Namespace) -> int:
    panel = load_panel(args.data)
    output_dir = _new_output("mine", args.output)
    result_dir, ranked = run_research(
        panel=panel,
        config=_agent_config(args),
        strategy=_strategy(args),
        output_dir=output_dir,
        data_source=args.data,
    )
    _print_finish(result_dir, ranked)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    from .ui import serve_ui

    serve_ui(runs_dir=args.runs_dir, port=args.port, open_browser=args.open)
    return 0


def _add_agent_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rounds", type=int, default=6, help="number of research rounds")
    parser.add_argument("--batch-size", type=int, default=8, help="candidates per round")
    parser.add_argument("--top-n", type=int, default=10, help="rows in the summary report")
    parser.add_argument("--horizon", type=int, default=1, help="forward-return horizon in trading days")
    parser.add_argument("--train-ratio", type=float, default=0.60)
    parser.add_argument("--valid-ratio", type=float, default=0.20)
    parser.add_argument("--min-coverage", type=float, default=0.60)
    parser.add_argument("--quantile", type=float, default=0.20)
    parser.add_argument("--min-ic-days", type=int, default=10)
    parser.add_argument("--output", type=str, default=None, help="output directory")
    parser.add_argument("--llm", action="store_true", help="use an OpenAI-compatible LLM proposer")
    parser.add_argument("--model", type=str, default=None, help="LLM model name")
    parser.add_argument("--provider", choices=["auto", "openai", "deepseek"], default="auto", help="LLM provider")
    parser.add_argument("--api-base", type=str, default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--entry-delay", type=int, default=1, help="trading days from signal close to entry open")
    parser.add_argument(
        "--exit-mode",
        choices=["next_open", "next_close"],
        default="next_open",
        help="exit at the open or close one trading day after entry",
    )
    parser.add_argument(
        "--fee-rate",
        type=float,
        default=0.0001,
        help="one-way transaction fee rate applied to each buy or sell trade",
    )
    parser.add_argument(
        "--generator",
        choices=["template", "dsl"],
        default="dsl",
        help="factor generator: fixed templates or open-ended safe DSL mutation",
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.95,
        help="reject a factor when absolute correlation with an existing signal exceeds this threshold",
    )
    parser.add_argument(
        "--neutralize",
        action="store_true",
        help="include size/liquidity-neutralized variants of non-size factors",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rdagent-win",
        description="Windows-native factor research agent inspired by Microsoft RD-Agent.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate synthetic data and run the full demo")
    demo.add_argument("--instruments", type=int, default=40)
    demo.add_argument("--periods", type=int, default=520)
    demo.add_argument("--seed", type=int, default=2026)
    demo.add_argument("--end-date", type=str, default="2025-12-31")
    _add_agent_args(demo)
    demo.set_defaults(func=cmd_demo)

    mine = sub.add_parser("mine", help="run factor mining on a CSV or Parquet panel")
    mine.add_argument("--data", required=True, help="CSV/Parquet path with date, instrument, close and optional OHLCV")
    _add_agent_args(mine)
    mine.set_defaults(func=cmd_mine)

    ui = sub.add_parser("ui", help="start the local visual dashboard")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--runs-dir", type=str, default="runs")
    ui.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    ui.set_defaults(func=cmd_ui)

    gen = sub.add_parser("generate-data", help="generate a Windows-friendly demo OHLCV CSV")
    gen.add_argument("--output", type=str, default="data/demo_ohlcv.csv")
    gen.add_argument("--instruments", type=int, default=40)
    gen.add_argument("--periods", type=int, default=520)
    gen.add_argument("--seed", type=int, default=2026)
    gen.add_argument("--end-date", type=str, default="2025-12-31")
    gen.set_defaults(func=cmd_generate_data)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)
