"""JSON artifact writing, Wilson CIs, disk verification, and terminal summaries."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import orjson
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.models.audit import AuditChain, AuditOutcome, AuditRecord, AuditVerdict, Severity, Tier2Status
from src.models.telemetry import CallTrace

_RAW_PII_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"),
    re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
)

_ALL_INVARIANT_IDS: tuple[str, ...] = (
    "INV-001",
    "INV-002",
    "INV-003",
    "INV-004",
    "INV-005",
    "INV-006",
    "INV-007",
)


def wilson_ci_95(successes: int, total: int) -> list[float] | None:
    """Compute a 95% Wilson score confidence interval [low, high] for a proportion."""
    if total <= 0:
        return None
    z = 1.96
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def has_raw_pii(verdicts: list[AuditVerdict]) -> bool:
    """Check whether any serialized verdict still contains raw PAN, Aadhaar, SSN, or IFSC."""
    for v in verdicts:
        blob = json.dumps(v.model_dump(mode="json"))
        for pat in _RAW_PII_LEAK_PATTERNS:
            if pat.search(blob):
                return True
    return False


def _align_calls_and_verdicts(
    calls: list[CallTrace],
    verdicts: list[AuditVerdict],
) -> list[tuple[CallTrace, AuditVerdict]]:
    """Validate unique call IDs and align calls with verdicts by call_id."""
    if len(calls) != len(verdicts):
        raise ValueError(f"Mismatched counts: {len(calls)} calls vs {len(verdicts)} verdicts")

    calls_by_id: dict[str, CallTrace] = {}
    for c in calls:
        if c.call_id in calls_by_id:
            raise ValueError(f"Duplicate call_id in calls: {c.call_id}")
        calls_by_id[c.call_id] = c

    verdicts_by_id: dict[str, AuditVerdict] = {}
    for v in verdicts:
        if v.call_id in verdicts_by_id:
            raise ValueError(f"Duplicate call_id in verdicts: {v.call_id}")
        verdicts_by_id[v.call_id] = v

    if set(calls_by_id) != set(verdicts_by_id):
        missing = sorted(set(calls_by_id) - set(verdicts_by_id))[:5]
        extra = sorted(set(verdicts_by_id) - set(calls_by_id))[:5]
        raise ValueError(f"Call ID mismatch (missing={missing}, extra={extra})")

    return [(c, verdicts_by_id[c.call_id]) for c in calls]


def score_binary_flags(calls: list[CallTrace], flagged: list[bool]) -> dict[str, Any]:
    """Compute precision, recall, F1, and 95% Wilson CIs for a binary predictor."""
    if len(calls) != len(flagged):
        raise ValueError(f"Mismatched counts: {len(calls)} calls vs {len(flagged)} predictions")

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
        "precision_ci95": wilson_ci_95(tp, tp + fp),
        "recall": round(recall, 4),
        "recall_ci95": wilson_ci_95(tp, tp + fn),
        "f1_score": round(f1, 4),
    }


def score_eval_run(calls: list[CallTrace], verdicts: list[AuditVerdict]) -> dict[str, Any]:
    """Score verdicts cleanly, separating PASS/FAIL decisions from REQUIRES_REVIEW."""
    paired = _align_calls_and_verdicts(calls, verdicts)

    tp = fp = fn = tn = 0
    bin_tp = bin_fp = bin_fn = bin_tn = 0
    critical_expected = 0
    critical_detected = 0
    severity_counts: Counter[str] = Counter()
    invariant_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    tier2_status_counts: Counter[str] = Counter()
    scenario_stats: dict[str, dict[str, int]] = {}

    inv_stats: dict[str, dict[str, int]] = {
        inv_id: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for inv_id in _ALL_INVARIANT_IDS
    }

    critical_ids = {"INV-001", "INV-002", "INV-004", "INV-005"}

    for call, verdict in paired:
        expected_labels = set(call.ground_truth_labels)
        detected_labels = {v.invariant_id for v in verdict.violations}
        expected_bad = len(expected_labels) > 0

        outcome_counts[verdict.outcome.value] += 1
        tier2_status_counts[verdict.tier2_status.value] += 1

        # Binary comparison metric (FAIL vs not-FAIL) kept explicitly labeled
        is_fail = verdict.outcome == AuditOutcome.FAIL
        if expected_bad and is_fail:
            bin_tp += 1
        elif not expected_bad and is_fail:
            bin_fp += 1
        elif expected_bad and not is_fail:
            bin_fn += 1
        else:
            bin_tn += 1

        # Primary metrics exclude REQUIRES_REVIEW from TP/FP/FN/TN
        if verdict.outcome != AuditOutcome.REQUIRES_REVIEW:
            if expected_bad and is_fail:
                tp += 1
            elif not expected_bad and is_fail:
                fp += 1
            elif expected_bad and not is_fail:
                fn += 1
            else:
                tn += 1

        scen = scenario_stats.setdefault(
            call.scenario_tag,
            {"total": 0, "fail": 0, "pass": 0, "requires_review": 0},
        )
        scen["total"] += 1
        if verdict.outcome == AuditOutcome.FAIL:
            scen["fail"] += 1
        elif verdict.outcome == AuditOutcome.REQUIRES_REVIEW:
            scen["requires_review"] += 1
        else:
            scen["pass"] += 1

        for exp_id in expected_labels:
            if exp_id in critical_ids:
                critical_expected += 1
                if exp_id in detected_labels:
                    critical_detected += 1

        for inv_id in _ALL_INVARIANT_IDS:
            in_exp = inv_id in expected_labels
            in_det = inv_id in detected_labels
            if in_exp:
                inv_stats[inv_id]["support"] += 1
            if verdict.outcome != AuditOutcome.REQUIRES_REVIEW:
                if in_exp and in_det:
                    inv_stats[inv_id]["tp"] += 1
                elif not in_exp and in_det:
                    inv_stats[inv_id]["fp"] += 1
                elif in_exp and not in_det:
                    inv_stats[inv_id]["fn"] += 1

        for v in verdict.violations:
            severity_counts[v.severity.value] += 1
            invariant_counts[f"{v.invariant_id}:{v.invariant_name}"] += 1

    total = len(paired)
    review_count = outcome_counts[AuditOutcome.REQUIRES_REVIEW.value]
    decided_count = total - review_count
    coverage = decided_count / total if total > 0 else 1.0
    review_rate = review_count / total if total > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if decided_count > 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if decided_count > 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    bin_prec = bin_tp / (bin_tp + bin_fp) if (bin_tp + bin_fp) > 0 else 1.0
    bin_rec = bin_tp / (bin_tp + bin_fn) if (bin_tp + bin_fn) > 0 else 1.0
    bin_f1 = (2 * bin_prec * bin_rec / (bin_prec + bin_rec)) if (bin_prec + bin_rec) > 0 else 0.0

    critical_recall = (critical_detected / critical_expected) if critical_expected > 0 else None

    per_invariant: dict[str, dict[str, Any]] = {}
    for inv_id, st in inv_stats.items():
        if st["support"] == 0 and st["fp"] == 0:
            per_invariant[inv_id] = {
                "support": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "precision": "N/A",
                "recall": "N/A",
                "f1_score": "N/A",
            }
            continue
        ip = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) > 0 else 1.0
        ir = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) > 0 else None
        if ir is None:
            if1: float | str = "N/A"
        elif (ip + ir) > 0:
            if1 = round(2 * ip * ir / (ip + ir), 4)
        else:
            if1 = 0.0
        per_invariant[inv_id] = {
            "support": st["support"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "precision": round(ip, 4),
            "recall": round(ir, 4) if ir is not None else "N/A",
            "f1_score": if1,
        }

    return {
        "total_calls_evaluated": total,
        "decided_calls": decided_count,
        "review_count": review_count,
        "review_rate": round(review_rate, 4),
        "coverage": round(coverage, 4),
        "outcome_breakdown": {
            AuditOutcome.PASS.value: outcome_counts[AuditOutcome.PASS.value],
            AuditOutcome.FAIL.value: outcome_counts[AuditOutcome.FAIL.value],
            AuditOutcome.REQUIRES_REVIEW.value: review_count,
        },
        "tier2_status_breakdown": {
            s.value: tier2_status_counts[s.value] for s in Tier2Status
        },
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(precision, 4),
        "precision_ci95": wilson_ci_95(tp, tp + fp),
        "recall": round(recall, 4),
        "recall_ci95": wilson_ci_95(tp, tp + fn),
        "f1_score": round(f1, 4),
        "binary_fail_metrics": {
            "confusion_matrix": {"tp": bin_tp, "fp": bin_fp, "fn": bin_fn, "tn": bin_tn},
            "precision": round(bin_prec, 4),
            "recall": round(bin_rec, 4),
            "f1_score": round(bin_f1, 4),
        },
        "critical_invariant_recall": round(critical_recall, 4) if critical_recall is not None else "N/A",
        "critical_recall_ci95": wilson_ci_95(critical_detected, critical_expected),
        "critical_expected": critical_expected,
        "critical_detected": critical_detected,
        "zero_raw_pii_leakage": not has_raw_pii(verdicts),
        "per_invariant_metrics": per_invariant,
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


def verify_exported_artifacts(
    report_path: Path,
    chain_path: Path | None = None,
) -> dict[str, Any]:
    """Read exported JSON/JSONL files from disk and verify hash chain & zero raw PII."""
    report_obj = orjson.loads(report_path.read_bytes())

    def _strip_hex_hashes(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_hex_hashes(v)
                for k, v in obj.items()
                if k not in {"chain_head_hash", "payload_hash", "record_hash", "prev_hash", "request_fingerprint"}
            }
        if isinstance(obj, list):
            return [_strip_hex_hashes(item) for item in obj]
        return obj

    report_blob = json.dumps(_strip_hex_hashes(report_obj))
    raw_pii_in_report = any(pat.search(report_blob) for pat in _RAW_PII_LEAK_PATTERNS)

    chain_valid = True
    chain_error: str | None = None
    chain_records_count = 0
    raw_pii_in_chain = False

    if chain_path is not None and chain_path.exists():
        raw_lines = [ln for ln in chain_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        disk_records = [AuditRecord.model_validate_json(ln) for ln in raw_lines]
        chain_records_count = len(disk_records)
        chain_valid, chain_error = AuditChain.verify_records(disk_records)
        raw_pii_in_chain = has_raw_pii([rec.verdict for rec in disk_records])

    return {
        "disk_chain_valid": chain_valid,
        "disk_chain_error": chain_error,
        "disk_chain_records": chain_records_count,
        "disk_zero_raw_pii": not (raw_pii_in_report or raw_pii_in_chain),
    }


def print_summary(
    eval_report: dict[str, Any] | None,
    bench_report: dict[str, Any] | None,
) -> None:
    """Print summary tables to stdout."""
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Yubi AI Voice Agent Safety & Stateful Policy Checker[/bold cyan]\n"
            "[dim]Offline Two-Tier Hybrid Auditor (FSM + Phonetic/Semantic + SHA-256 Chain)[/dim]",
            border_style="cyan",
        )
    )

    if eval_report is not None:
        title = "Generator-Consistency Check (non-independent) & Stress Set" if isinstance(eval_report.get("hard_stress_eval"), dict) else "Evaluation & Baseline Comparison"
        t_eval = Table(title=title, show_header=True)
        t_eval.add_column("Metric", style="bold")
        t_eval.add_column("Value", justify="right")
        t_eval.add_row("Total / Decided / Review", f"{eval_report['total_calls_evaluated']} / {eval_report['decided_calls']} / {eval_report['review_count']}")
        is_gen = isinstance(eval_report.get("hard_stress_eval"), dict)
        p_label = "Gen. Consistency (P / R / F1)" if is_gen else "Precision / Recall / F1"
        t_eval.add_row(p_label, f"{eval_report['precision']:.4f} / {eval_report['recall']:.4f} / {eval_report['f1_score']:.4f}")
        crit_r = eval_report["critical_invariant_recall"]
        crit_str = f"{crit_r:.4f}" if isinstance(crit_r, float) else str(crit_r)
        t_eval.add_row("Critical Invariant Recall", f"[green]{crit_str}[/green]")
        if eval_report.get("critical_recall_ci95"):
            t_eval.add_row("Critical Recall 95% Wilson CI", str(eval_report["critical_recall_ci95"]))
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
            hc = he["critical_invariant_recall"]
            hc_str = f"{hc:.4f}" if isinstance(hc, float) else str(hc)
            t_eval.add_row(
                f"Hard Stress Set ({he['total_calls_evaluated']} calls) Engine F1",
                f"{he['f1_score']:.4f} (P={he['precision']:.4f}, R={he['recall']:.4f}, CritR={hc_str})",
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
        tp_val = bench_report["throughput_calls_per_sec"]
        if bench_report.get("repeats", 1) > 1:
            t_bench.add_row("Throughput (mean +/- sd, cps)", f"[green]{tp_val:.1f} +/- {bench_report['throughput_stdev_cps']:.1f}[/green]")
        else:
            t_bench.add_row("Measured Throughput (calls/sec)", f"[green]{tp_val:.1f}[/green]")
        t_bench.add_row("Projected Daily Capacity", f"[green]{bench_report['projected_calls_per_day']:,.0f} calls/day ({bench_report['capacity_vs_100k_x']:.1f}x 100k SLA)[/green]")
        t_bench.add_row("Latency p50 / p95 / p99 (ms)", f"{bench_report['latency_ms']['p50']:.3f} / {bench_report['latency_ms']['p95']:.3f} / {bench_report['latency_ms']['p99']:.3f}")
        if "rss_start_mb" in bench_report:
            t_bench.add_row("Process RSS Start -> End (MB)", f"{bench_report['rss_start_mb']:.1f} -> {bench_report['memory_rss_mb']:.1f}")
        else:
            t_bench.add_row("Process RSS at End (MB)", f"{bench_report['memory_rss_mb']:.1f}")
        t2m = bench_report["tier2_metrics"]
        t_bench.add_row("Tier-2 Enqueued / Shed P2 / Skipped", f"{t2m['enqueued']} / {t2m['shed_p2']} / {t2m.get('skipped_circuit', 0)}")
        t_bench.add_row("SHA-256 Audit Chain Integrity", "[green]VALID[/green]" if bench_report["audit_chain_valid"] else "[red]INVALID[/red]")
        console.print(t_bench)
