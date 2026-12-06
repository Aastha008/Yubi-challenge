"""Tests for CLI entrypoints, exit codes, and structured JSON logging."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

from src import cli
from src.logging_utils import JsonLogFormatter, get_logger, log_event


def test_cli_run_all_smoke(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "run-all",
            "--calls",
            "200",
            "--eval-calls",
            "50",
            "--workers",
            "2",
            "--seed",
            "42",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "audit_chain.jsonl").exists()
    assert (tmp_path / "audit_report.json").exists()


def test_cli_subcommands_eval_benchmark_and_ablation(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_gen"
    assert cli.main(["eval", "--eval-calls", "40", "--seed", "7", "--output-dir", str(eval_dir)]) == 0
    assert (eval_dir / "audit_report.json").exists()

    file_eval_dir = tmp_path / "eval_file"
    assert (
        cli.main(
            [
                "eval",
                "--input-file",
                "tests/fixtures/review_calls/independent_review_set.json",
                "--output-dir",
                str(file_eval_dir),
            ]
        )
        == 0
    )
    assert (file_eval_dir / "audit_report.json").exists()

    bench_dir = tmp_path / "bench"
    assert (
        cli.main(
            [
                "benchmark",
                "--calls",
                "100",
                "--workers",
                "2",
                "--repeats",
                "2",
                "--output-dir",
                str(bench_dir),
            ]
        )
        == 0
    )
    bench_report = json.loads((bench_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert bench_report["benchmark"]["repeats"] == 2

    ablation_dir = tmp_path / "ablation"
    assert cli.main(["ablation", "--calls", "100", "--repeats", "1", "--workers", "2", "--output-dir", str(ablation_dir)]) == 0
    assert (ablation_dir / "ablation_report.json").exists()


def test_cli_failure_exit_codes(monkeypatch, tmp_path: Path) -> None:
    from src.models.audit import AuditChain

    def _base_eval(**overrides):
        rep = {
            "total_calls_evaluated": 10,
            "decided_calls": 10,
            "review_count": 0,
            "precision": 1.0,
            "recall": 1.0,
            "f1_score": 1.0,
            "critical_invariant_recall": 1.0,
            "zero_raw_pii_leakage": True,
            "severity_breakdown": {"CRITICAL": 2, "HIGH": 1, "MEDIUM": 0, "LOW": 0},
        }
        rep.update(overrides)
        return rep, AuditChain()

    def _base_bench(**overrides):
        rep = {
            "calls_audited": 10,
            "workers": 2,
            "repeats": 1,
            "wall_time_sec": 0.01,
            "throughput_calls_per_sec": 1000.0,
            "throughput_stdev_cps": 0.0,
            "projected_calls_per_day": 86_400_000.0,
            "capacity_vs_100k_x": 864.0,
            "latency_ms": {"p50": 1.0, "p95": 2.0, "p99": 3.0},
            "tier2_metrics": {"enqueued": 2, "shed_p2": 0, "skipped_circuit": 0},
            "sla_daily_target": 100_000,
            "meets_sla": True,
            "p50_latency_ms": 1.0,
            "p95_latency_ms": 2.0,
            "p99_latency_ms": 3.0,
            "rss_start_mb": 40.0,
            "rss_delta_mb": 1.0,
            "memory_rss_mb": 41.0,
            "audit_chain_valid": True,
            "tier2_stats": {
                "invocations": 2,
                "shed_p2": 0,
                "skipped_circuit": 0,
                "errors": 0,
                "backpressure_waits": 0,
            },
            "outcome_breakdown": {"PASS": 10, "FAIL": 0, "REQUIRES_REVIEW": 0},
        }
        rep.update(overrides)
        return rep, AuditChain()

    monkeypatch.setattr(cli, "run_eval", lambda **kw: _base_eval(critical_invariant_recall=0.5))
    assert cli.main(["eval", "--output-dir", str(tmp_path / "rc2")]) == 2

    monkeypatch.setattr(cli, "run_eval", lambda **kw: _base_eval(zero_raw_pii_leakage=False))
    assert cli.main(["eval", "--output-dir", str(tmp_path / "rc3")]) == 3

    monkeypatch.setattr(cli, "run_benchmark", lambda **kw: _base_bench(audit_chain_valid=False))
    assert cli.main(["benchmark", "--output-dir", str(tmp_path / "rc4")]) == 4

    monkeypatch.setattr(cli, "run_benchmark", lambda **kw: _base_bench(projected_calls_per_day=50_000.0))
    assert cli.main(["benchmark", "--output-dir", str(tmp_path / "rc5")]) == 5


def test_logging_utils_json_formatter_and_log_event() -> None:
    formatter = JsonLogFormatter()
    logger = get_logger("voice_safety.test_logger", level=logging.INFO)
    # Second call reuses existing StreamHandler without duplicating handlers.
    assert get_logger("voice_safety.test_logger", level=logging.DEBUG) is logger
    assert len(logger.handlers) == 1

    log_event(logger, logging.INFO, "audit_test_event", call_id="c-1", outcome="PASS")

    record = logging.LogRecord(
        name="voice_safety.test_logger",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="boom",
        args=(),
        exc_info=None,
    )
    record.structured_fields = {"call_id": "c-2", "latency_ms": 4.2}
    try:
        raise ValueError("sample error")
    except ValueError:
        import sys as _sys

        record.exc_info = _sys.exc_info()

    payload = json.loads(formatter.format(record))
    assert payload["level"] == "ERROR"
    assert payload["msg"] == "boom"
    assert payload["call_id"] == "c-2"
    assert payload["latency_ms"] == 4.2
    assert "ValueError: sample error" in payload["exc"]
