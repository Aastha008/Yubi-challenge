"""CLI entrypoint for running evaluation, benchmarks, or both."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.benchmark.runner import run_benchmark, run_eval
from src.logging_utils import get_logger, log_event
from src.reporting.report import print_summary, write_artifacts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-safety",
        description="Yubi AI Voice Agent Safety & Invariant Verification Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("eval", "benchmark", "run-all"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=42, help="Random seed")
        p.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Output directory")
        p.add_argument("--log-level", type=str, default="WARNING", help="Log level")
        if name in ("eval", "run-all"):
            p.add_argument("--eval-calls", type=int, default=400, help="Calls to evaluate")
        if name in ("benchmark", "run-all"):
            p.add_argument("--calls", type=int, default=10000, help="Calls for burst benchmark")
            p.add_argument("--workers", type=int, default=8, help="Tier-2 async worker count")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logger = get_logger("voice_safety.cli", getattr(logging, args.log_level.upper(), logging.WARNING))

    eval_report = None
    bench_report = None
    chain = None

    if args.command in ("eval", "run-all"):
        eval_report, chain = run_eval(num_calls=args.eval_calls, seed=args.seed)
        log_event(logger, logging.INFO, "Evaluation complete", f1=eval_report["f1_score"])

    if args.command in ("benchmark", "run-all"):
        bench_report, bench_chain = run_benchmark(
            num_calls=args.calls,
            seed=args.seed,
            num_workers=args.workers,
        )
        chain = bench_chain
        log_event(
            logger,
            logging.INFO,
            "Benchmark complete",
            throughput_cps=bench_report["throughput_calls_per_sec"],
        )

    written = write_artifacts(args.output_dir, eval_report, bench_report, audit_chain=chain)
    print_summary(eval_report, bench_report)
    print(f"Artifacts written: {written}")

    # Exit non-zero if any safety or throughput gate fails
    if eval_report is not None:
        if eval_report["critical_invariant_recall"] < 1.0:
            return 2
        if not eval_report["zero_raw_pii_leakage"]:
            return 3
    if bench_report is not None:
        if not bench_report["audit_chain_valid"]:
            return 4
        if bench_report["projected_calls_per_day"] < 100_000:
            return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
