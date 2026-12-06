"""Evaluation, independent fixture scoring, routing ablation, and burst benchmarks."""

from __future__ import annotations

import asyncio
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import psutil

from src.adapters.base import BaseSemanticAdapter, SemanticScoreResult
from src.adapters.offline import OfflineSemanticAdapter
from src.adversarial.generator import _make_clean_call, make_hard_eval_calls, make_test_calls
from src.benchmark.baseline import run_keyword_baseline
from src.models.audit import AuditChain, AuditOutcome
from src.models.telemetry import CallTrace, CallTurn
from src.pipeline.engine import AuditPipeline
from src.reporting.report import score_binary_flags, score_eval_run


def load_calls_from_file(path: Path) -> list[CallTrace]:
    """Load CallTrace entries from a JSON array or JSONL file."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        items = orjson.loads(raw)
        return [CallTrace.model_validate(item) for item in items]
    return [CallTrace.model_validate_json(line) for line in raw.splitlines() if line.strip()]


def run_file_eval(input_file: Path) -> tuple[dict[str, Any], AuditChain]:
    """Evaluate an independently authored JSON/JSONL call fixture."""
    calls = load_calls_from_file(input_file)
    pipeline = AuditPipeline()
    verdicts = [pipeline.audit_call(c) for c in calls]

    chain = AuditChain()
    chain.append_batch(verdicts)
    chain_valid, chain_err = chain.verify()

    metrics = score_eval_run(calls, verdicts)
    metrics["source_file"] = str(input_file)
    metrics["keyword_baseline"] = score_binary_flags(calls, run_keyword_baseline(calls))
    metrics["missed_call_ids"] = [
        c.call_id
        for c, v in zip(calls, verdicts)
        if (len(c.ground_truth_labels) > 0) != (v.outcome == AuditOutcome.FAIL)
    ]
    metrics["audit_chain_valid"] = chain_valid
    metrics["audit_chain_error"] = chain_err
    metrics["chain_head_hash"] = chain.head_hash
    return metrics, chain


def run_eval(num_calls: int = 400, seed: int = 42) -> tuple[dict[str, Any], AuditChain]:
    """Run standard and hard stress evaluations alongside a keyword-only baseline."""
    pipeline = AuditPipeline()
    calls = make_test_calls(num_calls=num_calls, seed=seed)
    verdicts = [pipeline.audit_call(c) for c in calls]

    chain = AuditChain()
    chain.append_batch(verdicts)
    chain_valid, chain_err = chain.verify()

    metrics = score_eval_run(calls, verdicts)
    metrics["keyword_baseline"] = score_binary_flags(calls, run_keyword_baseline(calls))

    hard_calls = make_hard_eval_calls(num_calls=150, seed=seed + 500)
    hard_verdicts = [pipeline.audit_call(c) for c in hard_calls]
    hard_engine = score_eval_run(hard_calls, hard_verdicts)
    hard_baseline = score_binary_flags(hard_calls, run_keyword_baseline(hard_calls))
    metrics["hard_stress_eval"] = {
        "engine": hard_engine,
        "keyword_baseline": hard_baseline,
    }

    metrics["audit_chain_valid"] = chain_valid
    metrics["audit_chain_error"] = chain_err
    metrics["chain_head_hash"] = chain.head_hash
    return metrics, chain


def _make_mostly_clean_calls(num_calls: int, seed: int) -> list[CallTrace]:
    """Build a 90% clean / 10% violating corpus simulating low-incident traffic."""
    rng = random.Random(seed)
    mixed = make_test_calls(num_calls=num_calls, seed=seed + 1)
    violating = [c for c in mixed if c.ground_truth_labels]
    calls: list[CallTrace] = []
    for i in range(num_calls):
        if i % 10 == 0 and violating:
            base = violating[(i // 10) % len(violating)]
            calls.append(base.model_copy(update={"call_id": f"clean90-{i:05d}-viol"}))
        else:
            c = _make_clean_call(i, rng)
            calls.append(c.model_copy(update={"call_id": f"clean90-{i:05d}-ok"}))
    return calls


class _SlowProbeAdapter(BaseSemanticAdapter):
    """Fixed-delay adapter used only by the small controlled overload probe."""

    def __init__(self, delay_sec: float = 0.004) -> None:
        self._delay_sec = delay_sec
        self._inner = OfflineSemanticAdapter()

    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        time.sleep(self._delay_sec)
        return self._inner.score_turn(turn, call)


def run_routing_ablation(
    num_calls: int = 1000,
    seed: int = 42,
    repeats: int = 3,
    num_workers: int = 4,
    max_concurrency: int = 24,
) -> dict[str, Any]:
    """Compare Tier-1-only, selective Tier-2, and always-on Tier-2 on identical warmed inputs."""
    datasets: dict[str, list[CallTrace]] = {
        "mixed_corpus": make_test_calls(num_calls=num_calls, seed=seed),
        "mostly_clean_90pct": _make_mostly_clean_calls(num_calls=num_calls, seed=seed + 2000),
    }
    modes: list[tuple[str, bool, bool]] = [
        ("tier1_only", False, False),
        ("tier1_selective_tier2", True, False),
        ("tier1_always_on_tier2", True, True),
    ]

    results: dict[str, dict[str, Any]] = {}
    for ds_name, calls in datasets.items():
        ds_out: dict[str, Any] = {}
        for mode_name, enable_t2, always_t2 in modes:
            pipe = AuditPipeline(enable_tier2=enable_t2, always_run_tier2=always_t2)
            if calls:
                _ = pipe.audit_call(calls[0])  # Warm up classifier before timing

            wall_runs: list[float] = []
            last_out = None
            for _ in range(max(1, repeats)):
                out = asyncio.run(
                    pipe.audit_batch_async(
                        calls=calls,
                        num_workers=num_workers,
                        max_queue_size=max(256, num_calls),
                        max_concurrency=max_concurrency,
                    )
                )
                wall_runs.append(out.wall_time_sec)
                last_out = out

            assert last_out is not None
            med_wall = float(statistics.median(wall_runs))
            lats = np.array([v.total_latency_ms for v in last_out.verdicts], dtype=np.float64)
            scored = score_eval_run(calls, last_out.verdicts)
            ds_out[mode_name] = {
                "calls": len(calls),
                "repeats": max(1, repeats),
                "median_wall_sec": round(med_wall, 4),
                "measured_calls_per_sec": round(len(calls) / max(med_wall, 1e-6), 2),
                "p95_ms": round(float(np.percentile(lats, 95)), 3),
                "p99_ms": round(float(np.percentile(lats, 99)), 3),
                "tier2_invocations": last_out.tier2_metrics.enqueued,
                "f1_score": scored["f1_score"],
                "critical_invariant_recall": scored["critical_invariant_recall"],
            }
        results[ds_name] = ds_out

    # Controlled small-queue overload probe measuring waits, sheds, breaker skips, and reviews
    probe_calls = make_test_calls(num_calls=45, seed=seed + 3000)
    for j in range(15):
        c = _make_clean_call(1000 + j, random.Random(seed + 4000 + j))
        low_asr_turns = [
            t.model_copy(update={"asr": t.asr.model_copy(update={"confidence": 0.55})})
            for t in c.turns
        ]
        probe_calls.append(c.model_copy(update={"call_id": f"probe-p1-{j}", "turns": low_asr_turns}))
    probe_pipe = AuditPipeline(semantic_adapter=_SlowProbeAdapter(delay_sec=0.005))
    probe_out = asyncio.run(
        probe_pipe.audit_batch_async(
            calls=probe_calls,
            num_workers=2,
            max_queue_size=8,
            max_concurrency=32,
            shed_p2_watermark=0.25,
            circuit_latency_ms=1.0,
            offload_tier2_threads=True,
        )
    )
    probe_scored = score_eval_run(probe_calls, probe_out.verdicts)

    return {
        "timing_scope": "Full warmed AuditPipeline.audit_batch_async (Tier-1 + Tier-2 queue + SHA-256 chain)",
        "ablation": results,
        "overload_probe": {
            "calls": len(probe_calls),
            "queue_metrics": probe_out.tier2_metrics.to_dict(),
            "outcome_breakdown": probe_scored["outcome_breakdown"],
            "review_count": probe_scored["review_count"],
        },
    }


def run_benchmark(
    num_calls: int = 10000,
    seed: int = 42,
    num_workers: int = 4,
    max_queue_size: int = 4096,
    max_concurrency: int = 24,
    repeats: int = 1,
) -> tuple[dict[str, Any], AuditChain]:
    """Measure burst throughput (mean +/- stdev over repeats), latencies, and RSS growth."""
    pipeline = AuditPipeline()
    calls = make_test_calls(num_calls=num_calls, seed=seed + 1000)

    # Warm up the TF-IDF classifier before starting the timer
    if calls:
        _ = pipeline.audit_call(calls[0])

    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    wall_runs: list[float] = []
    cps_runs: list[float] = []
    batch_out = None
    for _ in range(max(1, repeats)):
        out = asyncio.run(
            pipeline.audit_batch_async(
                calls=calls,
                num_workers=num_workers,
                max_queue_size=max_queue_size,
                max_concurrency=max_concurrency,
            )
        )
        wall_runs.append(round(out.wall_time_sec, 4))
        cps_runs.append(len(calls) / max(out.wall_time_sec, 1e-6))
        batch_out = out

    assert batch_out is not None
    latencies = np.array([v.total_latency_ms for v in batch_out.verdicts], dtype=np.float64)
    tier1_lats = np.array([v.tier1_latency_ms for v in batch_out.verdicts], dtype=np.float64)
    throughput_mean = float(statistics.mean(cps_runs))
    throughput_sd = float(statistics.stdev(cps_runs)) if len(cps_runs) > 1 else 0.0
    projected_daily = throughput_mean * 86400.0
    rss_end_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    bench_report: dict[str, Any] = {
        "calls_audited": len(calls),
        "repeats": max(1, repeats),
        "wall_time_sec": round(float(statistics.median(wall_runs)), 4),
        "wall_times_sec": wall_runs,
        "throughput_calls_per_sec": round(throughput_mean, 2),
        "throughput_stdev_cps": round(throughput_sd, 2),
        "projected_calls_per_day": round(projected_daily, 0),
        "capacity_vs_100k_x": round(projected_daily / 100_000.0, 2),
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 4),
            "p95": round(float(np.percentile(latencies, 95)), 4),
            "p99": round(float(np.percentile(latencies, 99)), 4),
            "max": round(float(np.max(latencies)), 4),
            "tier1_p99": round(float(np.percentile(tier1_lats, 99)), 4),
        },
        "rss_start_mb": round(rss_start_mb, 2),
        "memory_rss_mb": round(rss_end_mb, 2),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
        "tier2_metrics": batch_out.tier2_metrics.to_dict(),
        "audit_chain_valid": batch_out.chain_valid,
        "audit_chain_error": batch_out.chain_error,
        "chain_head_hash": batch_out.audit_chain.head_hash,
    }
    return bench_report, batch_out.audit_chain


def run_review_calibration(
    input_file: Path,
    thresholds: tuple[float, ...] = (0.20, 0.30, 0.38, 0.50),
) -> list[dict[str, Any]]:
    """Sweep Tier-2 ambiguity thresholds across all calls to quantify precision/recall/review-rate trade-offs."""
    calls = load_calls_from_file(input_file)
    rows: list[dict[str, Any]] = []
    for th in thresholds:
        pipe = AuditPipeline(
            always_run_tier2=True,
            ambiguity_review_threshold=th,
            ambiguity_require_low_asr=False,
        )
        verdicts = [pipe.audit_call(c) for c in calls]
        scored = score_eval_run(calls, verdicts)
        rows.append(
            {
                "threshold": th,
                "total": scored["total_calls_evaluated"],
                "decided": scored["decided_calls"],
                "review_count": scored["review_count"],
                "review_rate": scored["review_rate"],
                "precision": scored["precision"],
                "recall": scored["recall"],
                "f1_score": scored["f1_score"],
                "critical_invariant_recall": scored["critical_invariant_recall"],
            }
        )
    return rows
