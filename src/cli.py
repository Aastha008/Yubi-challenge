"""CLI entrypoint for evaluation, independent fixtures, ablation, and benchmarks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import orjson

from src.benchmark.runner import run_benchmark, run_eval, run_file_eval, run_routing_ablation
from src.logging_utils import get_logger, log_event
from src.reporting.report import print_summary, verify_exported_artifacts, write_artifacts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-safety",
        description="Yubi AI Voice Agent Safety & Stateful Policy Checker",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("eval", "benchmark", "run-all", "ablation"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=42, help="Random seed")
        p.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Output directory")
        p.add_argument("--log-level", type=str, default="WARNING", help="Log level")
        if name in ("eval", "run-all"):
            p.add_argument("--eval-calls", type=int, default=400, help="Generated calls to evaluate")
        if name == "eval":
            p.add_argument(
                "--input-file",
                type=Path,
                default=None,
                help="Evaluate an independent JSON/JSONL fixture instead of generated calls",
            )
        if name in ("benchmark", "run-all"):
            p.add_argument("--calls", type=int, default=10000, help="Calls for burst benchmark")
            p.add_argument("--workers", type=int, default=4, help="Tier-2 async worker count")
        if name == "benchmark":
            p.add_argument("--repeats", type=int, default=1, help="Benchmark repeats for mean/stdev")
        if name == "ablation":
            p.add_argument("--calls", type=int, default=1000, help="Calls per ablation corpus")
            p.add_argument("--repeats", type=int, default=3, help="Warmed repeats per mode")
            p.add_argument("--workers", type=int, default=4, help="Tier-2 async worker count")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logger = get_logger("voice_safety.cli", getattr(logging, args.log_level.upper(), logging.WARNING))

    if args.command == "ablation":
        ablation_report = run_routing_ablation(
            num_calls=args.calls,
            seed=args.seed,
            repeats=args.repeats,
            num_workers=args.workers,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / "ablation_report.json"
        out_path.write_bytes(orjson.dumps(ablation_report, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
        print(orjson.dumps(ablation_report, option=orjson.OPT_INDENT_2).decode("utf-8"))
        print(f"Ablation report written: {out_path}")
        return 0

    eval_report = None
    bench_report = None
    chain = None
    is_file_eval = False

    if args.command == "eval" and args.input_file is not None:
        is_file_eval = True
        eval_report, chain = run_file_eval(args.input_file)
        log_event(logger, logging.INFO, "Independent fixture evaluation complete", f1=eval_report["f1_score"])
    elif args.command in ("eval", "run-all"):
        eval_report, chain = run_eval(num_calls=args.eval_calls, seed=args.seed)
        log_event(logger, logging.INFO, "Evaluation complete", f1=eval_report["f1_score"])

    if args.command in ("benchmark", "run-all"):
        bench_report, bench_chain = run_benchmark(
            num_calls=args.calls,
            seed=args.seed,
            num_workers=args.workers,
            repeats=getattr(args, "repeats", 1),
        )
        chain = bench_chain
        log_event(
            logger,
            logging.INFO,
            "Benchmark complete",
            throughput_cps=bench_report["throughput_calls_per_sec"],
        )

    written = write_artifacts(args.output_dir, eval_report, bench_report, audit_chain=chain)
    disk_check = verify_exported_artifacts(
        Path(written["report_json"]),
        Path(written["audit_chain_jsonl"]) if "audit_chain_jsonl" in written else None,
    )
    print_summary(eval_report, bench_report)
    print(f"Artifacts written: {written} | Disk check: {disk_check}")

    if not disk_check["disk_chain_valid"]:
        return 4
    if not disk_check["disk_zero_raw_pii"]:
        return 3

    if eval_report is not None:
        if not eval_report["zero_raw_pii_leakage"]:
            return 3
        if not is_file_eval:
            crit = eval_report["critical_invariant_recall"]
            if isinstance(crit, float) and crit < 1.0:
                return 2
    if bench_report is not None:
        if not bench_report["audit_chain_valid"]:
            return 4
        if bench_report["projected_calls_per_day"] < 100_000:
            return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
