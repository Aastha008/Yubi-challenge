"""Throughput, latency SLA, and bounded-queue backpressure tests."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from src.adapters.base import BaseSemanticAdapter, SemanticScoreResult
from src.adapters.offline import OfflineSemanticAdapter
from src.adversarial.generator import generate_adversarial_corpus
from src.invariants.compiler import load_policy
from src.models.audit import Severity
from src.models.telemetry import CallTrace, CallTurn
from src.pipeline.engine import AuditPipeline


class _SlowSemanticAdapter(BaseSemanticAdapter):
    """Simulates high Tier-2 inference latency while delegating to real offline scoring."""

    def __init__(self, delay_sec: float = 0.008) -> None:
        self._delay_sec = delay_sec
        self._inner = OfflineSemanticAdapter()

    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        time.sleep(self._delay_sec)
        return self._inner.score_turn(turn, call)


@pytest.mark.scale
def test_scale_sla_exceeds_100k_calls_per_day_with_bounded_p99() -> None:
    """2,000-call burst throughput exceeds 100k/day (1.16 cps) with low p99 latency."""
    pipeline = AuditPipeline()
    calls = generate_adversarial_corpus(num_calls=2000, seed=314)
    _ = pipeline.audit_call(calls[0])  # Warm up offline TF-IDF model

    out = asyncio.run(
        pipeline.audit_stream_async(
            calls=calls,
            num_workers=4,
            max_queue_size=2048,
            max_concurrency=16,
        )
    )
    throughput = len(calls) / max(out.wall_time_sec, 1e-6)
    projected_daily = throughput * 86400.0
    p99_ms = float(np.percentile([v.total_latency_ms for v in out.verdicts], 99))

    assert out.chain_valid
    assert projected_daily >= 1_000_000  # >= 10x the 100,000 calls/day requirement
    assert p99_ms < 100.0


@pytest.mark.scale
def test_backpressure_sheds_p2_samples_without_dropping_critical_alerts() -> None:
    """Under Tier-2 saturation, routine P2 samples are shed while 100% of critical P0 calls survive."""
    policy = load_policy()
    # Force 100% routine random sampling for clean calls to saturate small queue
    updated_thresholds = policy.thresholds.model_copy(update={"tier2_random_sample_rate": 1.0})
    saturated_policy = policy.model_copy(update={"thresholds": updated_thresholds})

    pipeline = AuditPipeline(
        policy=saturated_policy,
        semantic_adapter=_SlowSemanticAdapter(delay_sec=0.008),
    )
    calls = generate_adversarial_corpus(num_calls=120, seed=123)

    out = asyncio.run(
        pipeline.audit_stream_async(
            calls=calls,
            num_workers=2,
            max_queue_size=12,
            max_concurrency=64,
            shed_p2_watermark=0.40,
            circuit_latency_ms=5.0,
            offload_tier2_threads=True,
        )
    )

    # Backpressure / P2 shedding or circuit breaker must engage on saturated queue
    assert out.tier2_metrics.shed_p2 > 0 or out.tier2_metrics.circuit_trips > 0
    assert out.chain_valid

    # Every call with a CRITICAL ground-truth invariant must still be caught with zero drops
    critical_ids = {"INV-001", "INV-002", "INV-004", "INV-005"}
    for call, verdict in zip(calls, out.verdicts):
        expected_crit = set(call.ground_truth_labels) & critical_ids
        if expected_crit:
            detected_ids = {v.invariant_id for v in verdict.violations}
            assert expected_crit.issubset(detected_ids), (
                f"Missed critical invariant on {call.call_id}: expected {expected_crit}, got {detected_ids}"
            )
            assert verdict.highest_severity == Severity.CRITICAL
