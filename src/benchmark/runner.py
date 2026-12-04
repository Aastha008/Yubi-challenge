"""Evaluation and 100,000+ calls/day scale benchmark harness."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import numpy as np
import psutil

from src.adversarial.generator import generate_adversarial_corpus
from src.models.audit import AuditChain
from src.pipeline.engine import AuditPipeline
from src.reporting.report import compute_eval_metrics


def run_evaluation(num_calls: int = 400, seed: int = 42) -> tuple[dict[str, Any], AuditChain]:
    """Run adversarial red-team evaluation and compute precision/recall/F1."""
    pipeline = AuditPipeline()
    calls = generate_adversarial_corpus(num_calls=num_calls, seed=seed)
    verdicts = [pipeline.audit_call(c) for c in calls]

    chain = AuditChain()
    chain.append_batch(verdicts)
    chain_valid, chain_err = chain.verify()

    metrics = compute_eval_metrics(calls, verdicts)
    metrics["audit_chain_valid"] = chain_valid
    metrics["audit_chain_error"] = chain_err
    metrics["chain_head_hash"] = chain.head_hash
    return metrics, chain


def run_scale_benchmark(
    num_calls: int = 10000,
    seed: int = 42,
    num_workers: int = 4,
    max_queue_size: int = 4096,
    max_concurrency: int = 24,
) -> tuple[dict[str, Any], AuditChain]:
    """Benchmark concurrent burst throughput, latency percentiles, and backpressure."""
    pipeline = AuditPipeline()
    calls = generate_adversarial_corpus(num_calls=num_calls, seed=seed + 1000)

    # Warm up TF-IDF classifier before timing burst
    if calls:
        _ = pipeline.audit_call(calls[0])

    batch_out = asyncio.run(
        pipeline.audit_stream_async(
            calls=calls,
            num_workers=num_workers,
            max_queue_size=max_queue_size,
            max_concurrency=max_concurrency,
        )
    )

    latencies = np.array([v.total_latency_ms for v in batch_out.verdicts], dtype=np.float64)
    tier1_lats = np.array([v.tier1_latency_ms for v in batch_out.verdicts], dtype=np.float64)
    throughput = len(calls) / max(batch_out.wall_time_sec, 1e-6)
    projected_daily = throughput * 86400.0
    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

    bench_report: dict[str, Any] = {
        "calls_audited": len(calls),
        "wall_time_sec": round(batch_out.wall_time_sec, 4),
        "throughput_calls_per_sec": round(throughput, 2),
        "projected_calls_per_day": round(projected_daily, 0),
        "capacity_vs_100k_x": round(projected_daily / 100_000.0, 2),
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 4),
            "p95": round(float(np.percentile(latencies, 95)), 4),
            "p99": round(float(np.percentile(latencies, 99)), 4),
            "max": round(float(np.max(latencies)), 4),
            "tier1_p99": round(float(np.percentile(tier1_lats, 99)), 4),
        },
        "memory_rss_mb": round(rss_mb, 2),
        "tier2_metrics": batch_out.tier2_metrics.to_dict(),
        "audit_chain_valid": batch_out.chain_valid,
        "audit_chain_error": batch_out.chain_error,
        "chain_head_hash": batch_out.audit_chain.head_hash,
    }
    return bench_report, batch_out.audit_chain
