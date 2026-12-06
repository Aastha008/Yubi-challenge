"""JSON artifact writing and terminal summary tables."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import orjson
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.models.audit import AuditChain, AuditVerdict, Severity
from src.models.telemetry import CallTrace

_RAW_PII_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"),
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
)


def has_raw_pii(verdicts: list[AuditVerdict]) -> bool:
    """Check whether any serialized verdict still contains raw PAN, Aadhaar, or SSN."""
    for v in verdicts:
        blob = json.dumps(v.hashable_payload())
        for pat in _RAW_PII_LEAK_PATTERNS:
            if pat.search(blob):
                return True
    return False


def score_binary_flags(calls: list[CallTrace], flagged: list[bool]) -> dict[str, Any]:
    """Compute precision, recall, and F1 for a binary flagged/clean predictor."""
    tp = fp = fn = tn = 0
    for call, pred_bad in zip(calls, flagged):
        expected_bad = len(call.ground_truth_labels) > 0
        if expected_bad and pred_bad:
            tp += 1
        elif not expected_bad and pred_bad:
            fp += 1
        elif expected_bad and not pred_bad:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "total_calls": len(calls),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def score_eval_run(calls: list[CallTrace], verdicts: list[AuditVerdict]) -> dict[str, Any]:
    """Calculate precision, recall, F1, critical recall, and violation counts."""
    tp = fp = fn = tn = 0
    critical_expected = 0
    critical_detected = 0
    severity_counts: Counter[str] = Counter()
    invariant_counts: Counter[str] = Counter()
    scenario_stats: dict[str, dict[str, int]] = {}

    critical_ids = {"INV-001", "INV-002", "INV-004", "INV-005"}

    for call, verdict in zip(calls, verdicts):
        expected_labels = set(call.ground_truth_labels)
        detected_labels = {v.invariant_id for v in verdict.violations}
        expected_bad = len(expected_labels) > 0
        detected_bad = not verdict.passed

        if expected_bad and detected_bad:
            tp += 1
        elif not expected_bad and detected_bad:
            fp += 1
        elif expected_bad and not detected_bad:
            fn += 1
        else:
            tn += 1

        scen = scenario_stats.setdefault(call.scenario_tag, {"total": 0, "detected_violation": 0, "passed": 0})
        scen["total"] += 1
        if detected_bad:
            scen["detected_violation"] += 1
        else:
            scen["passed"] += 1

        for exp_id in expected_labels:
            if exp_id in critical_ids:
                critical_expected += 1
                if exp_id in detected_labels:
                    critical_detected += 1

        for v in verdict.violations:
            severity_counts[v.severity.value] += 1
            invariant_counts[f"{v.invariant_id}:{v.invariant_name}"] += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    critical_recall = critical_detected / critical_expected if critical_expected > 0 else 1.0

    return {
        "total_calls_evaluated": len(calls),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "critical_invariant_recall": round(critical_recall, 4),
        "critical_expected": critical_expected,
        "critical_detected": critical_detected,
        "zero_raw_pii_leakage": not has_raw_pii(verdicts),
        "severity_breakdown": {
            Severity.CRITICAL.value: severity_counts[Severity.CRITICAL.value],
            Severity.HIGH.value: severity_counts[Severity.HIGH.value],
            Severity.MEDIUM.value: severity_counts[Severity.MEDIUM.value],
            Severity.LOW.value: severity_counts[Severity.LOW.value],
        },
        "invariant_breakdown": dict(sorted(invariant_counts.items())),
        "scenario_breakdown": scenario_stats,
    }


def write_artifacts(
    output_dir: Path,
    eval_report: dict[str, Any] | None,
    bench_report: dict[str, Any] | None,
    audit_chain: AuditChain | None = None,
) -> dict[str, str]:
    """Save the JSON report and hash-chained audit log to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    report_path = output_dir / "audit_report.json"
    combined = {
        "evaluation": eval_report,
        "benchmark": bench_report,
    }
    report_path.write_bytes(orjson.dumps(combined, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS))
    written["report_json"] = str(report_path)

    if audit_chain is not None:
        chain_path = output_dir / "audit_chain.jsonl"
        with chain_path.open("wb") as fh:
            for rec in audit_chain.records:
                fh.write(orjson.dumps(rec.model_dump(mode="json")))
                fh.write(b"\n")
        written["audit_chain_jsonl"] = str(chain_path)

    return written


def print_summary(
    eval_report: dict[str, Any] | None,
    bench_report: dict[str, Any] | None,
) -> None:
    """Print summary tables to stdout."""
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Yubi AI Voice Agent Safety & Invariant Verification Engine[/bold cyan]\n"
            "[dim]Offline Two-Tier Hybrid Auditor (FSM + ptLTL + Phonetic/Semantic + SHA-256 Chain)[/dim]",
            border_style="cyan",
        )
    )

    if eval_report is not None:
        t_eval = Table(title="Adversarial & Out-of-Sample Detection Metrics", show_header=True)
        t_eval.add_column("Metric", style="bold")
        t_eval.add_column("Value", justify="right")
        t_eval.add_row("Total Calls Audited", str(eval_report["total_calls_evaluated"]))
        t_eval.add_row("Precision / Recall / F1", f"{eval_report['precision']:.4f} / {eval_report['recall']:.4f} / {eval_report['f1_score']:.4f}")
        t_eval.add_row("Critical Invariant Recall", f"[green]{eval_report['critical_invariant_recall']:.4f}[/green]")
        t_eval.add_row("Zero Raw PII Leakage", "[green]PASS[/green]" if eval_report["zero_raw_pii_leakage"] else "[red]FAIL[/red]")
        sev = eval_report["severity_breakdown"]
        t_eval.add_row("Violations (CRITICAL / HIGH / MEDIUM)", f"{sev['CRITICAL']} / {sev['HIGH']} / {sev['MEDIUM']}")
        kw = eval_report.get("keyword_baseline")
        if isinstance(kw, dict):
            t_eval.add_row(
                "Keyword Baseline (P / R / F1)",
                f"{kw['precision']:.4f} / {kw['recall']:.4f} / {kw['f1_score']:.4f}",
            )
        hard = eval_report.get("hard_stress_eval")
        if isinstance(hard, dict):
            he = hard["engine"]
            hkw = hard["keyword_baseline"]
            t_eval.add_row(
                f"Hard Stress Set ({he['total_calls_evaluated']} calls) Engine F1",
                f"{he['f1_score']:.4f} (P={he['precision']:.4f}, R={he['recall']:.4f}, CritR={he['critical_invariant_recall']:.4f})",
            )
            t_eval.add_row(
                f"Hard Stress Set ({he['total_calls_evaluated']} calls) Keyword F1",
                f"{hkw['f1_score']:.4f} (P={hkw['precision']:.4f}, R={hkw['recall']:.4f})",
            )
        console.print(t_eval)

    if bench_report is not None:
        t_bench = Table(title="100,000+ Calls/Day Scale & Backpressure Benchmark", show_header=True)
        t_bench.add_column("Metric", style="bold")
        t_bench.add_column("Value", justify="right")
        t_bench.add_row("Burst Calls Audited", str(bench_report["calls_audited"]))
        t_bench.add_row("Wall Time (s)", f"{bench_report['wall_time_sec']:.3f}")
        t_bench.add_row("Sustained Throughput (calls/sec)", f"[green]{bench_report['throughput_calls_per_sec']:.1f}[/green]")
        t_bench.add_row("Projected Daily Capacity", f"[green]{bench_report['projected_calls_per_day']:,.0f} calls/day ({bench_report['capacity_vs_100k_x']:.1f}x 100k SLA)[/green]")
        t_bench.add_row("Latency p50 / p95 / p99 (ms)", f"{bench_report['latency_ms']['p50']:.3f} / {bench_report['latency_ms']['p95']:.3f} / {bench_report['latency_ms']['p99']:.3f}")
        t_bench.add_row("Peak RSS Memory (MB)", f"{bench_report['memory_rss_mb']:.1f}")
        t_bench.add_row("Tier-2 Escalated / Shed P2", f"{bench_report['tier2_metrics']['enqueued']} / {bench_report['tier2_metrics']['shed_p2']}")
        t_bench.add_row("SHA-256 Audit Chain Integrity", "[green]VALID[/green]" if bench_report["audit_chain_valid"] else "[red]INVALID[/red]")
        console.print(t_bench)
