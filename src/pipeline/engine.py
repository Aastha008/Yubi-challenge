"""Main audit pipeline connecting Tier-1, Tier-2, and the hash chain."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Sequence

from src import __version__ as ENGINE_VERSION
from src.adapters.base import BaseSemanticAdapter
from src.invariants.compiler import CompiledPolicy, load_policy
from src.models.audit import (
    SEVERITY_ORDER,
    AuditChain,
    AuditOutcome,
    AuditVerdict,
    InvariantViolation,
    Severity,
    Tier2Status,
)
from src.models.telemetry import CallTrace
from src.pipeline.tier1 import Tier1Checker, Tier1Decision
from src.pipeline.tier2 import QueueStats, Tier2Evaluator, Tier2Result, Tier2WorkerPool


def _dedupe_violations(violations: list[InvariantViolation]) -> list[InvariantViolation]:
    """Keep only the highest-confidence hit for each (invariant, turn)."""
    best: dict[tuple[str, int], InvariantViolation] = {}
    for v in violations:
        key = (v.invariant_id, v.turn_index)
        prev = best.get(key)
        if prev is None or v.confidence > prev.confidence:
            best[key] = v
    return sorted(best.values(), key=lambda x: (-SEVERITY_ORDER[x.severity], x.turn_index, x.invariant_id))


def _calc_risk_score(violations: list[InvariantViolation]) -> tuple[float, Severity | None]:
    if not violations:
        return 0.0, None
    weights = {
        Severity.CRITICAL: 0.90,
        Severity.HIGH: 0.65,
        Severity.MEDIUM: 0.38,
        Severity.LOW: 0.15,
    }
    highest = max(violations, key=lambda v: SEVERITY_ORDER[v.severity]).severity
    base = max(weights[v.severity] * v.confidence for v in violations)
    multi_bonus = min(0.10, 0.03 * max(0, len(violations) - 1))
    return round(min(1.0, base + multi_bonus), 4), highest


def _resolve_outcome(
    violations: list[InvariantViolation],
    tier2_status: Tier2Status,
) -> AuditOutcome:
    """Resolve PASS / FAIL / REQUIRES_REVIEW consistently across sync and batch paths."""
    if violations:
        return AuditOutcome.FAIL
    if tier2_status in (Tier2Status.SKIPPED_CIRCUIT, Tier2Status.ERROR, Tier2Status.AMBIGUOUS_LOW_ASR):
        return AuditOutcome.REQUIRES_REVIEW
    return AuditOutcome.PASS


@dataclass
class BatchAuditOutput:
    """Output returned after auditing a batch of calls."""

    verdicts: list[AuditVerdict]
    audit_chain: AuditChain
    chain_valid: bool
    chain_error: str | None
    tier2_metrics: QueueStats
    wall_time_sec: float


class AuditPipeline:
    """Two-tier voice safety auditing pipeline."""

    def __init__(
        self,
        policy: CompiledPolicy | None = None,
        semantic_adapter: BaseSemanticAdapter | None = None,
        enable_tier2: bool = True,
        always_run_tier2: bool = False,
        ambiguity_review_threshold: float = 0.38,
        ambiguity_require_low_asr: bool = True,
    ) -> None:
        self.policy = policy or load_policy()
        self.tier1 = Tier1Checker(self.policy)
        self.tier2 = Tier2Evaluator(self.policy, semantic_adapter=semantic_adapter, ambiguity_review_threshold=ambiguity_review_threshold, ambiguity_require_low_asr=ambiguity_require_low_asr)
        self.enable_tier2 = enable_tier2
        self.always_run_tier2 = always_run_tier2

    def _build_verdict(
        self,
        call: CallTrace,
        decision: Tier1Decision,
        tier2_result: Tier2Result,
        tier1_ms: float,
        tier2_ms: float,
    ) -> AuditVerdict:
        merged = _dedupe_violations(decision.trace_state.violations + tier2_result.violations)
        risk_score, highest = _calc_risk_score(merged)
        outcome = _resolve_outcome(merged, tier2_result.status)
        return AuditVerdict(
            call_id=call.call_id,
            outcome=outcome,
            passed=(outcome == AuditOutcome.PASS),
            tier2_status=tier2_result.status,
            tier2_error=tier2_result.error,
            risk_score=risk_score,
            highest_severity=highest,
            violations=merged,
            fsm_trace=decision.trace_state.fsm_trace,
            escalated_to_tier2=(tier2_result.status in (Tier2Status.COMPLETED, Tier2Status.AMBIGUOUS_LOW_ASR)),
            escalation_reason=decision.escalation_reason,
            tier1_latency_ms=round(tier1_ms, 4),
            tier2_latency_ms=round(tier2_ms, 4),
            total_latency_ms=round(tier1_ms + tier2_ms, 4),
            redacted_transcript_summary=decision.trace_state.redacted_summaries,
            policy_version=self.policy.policy_version,
            engine_version=ENGINE_VERSION,
        )

    def _should_run_tier2(self, decision: Tier1Decision) -> bool:
        if not self.enable_tier2:
            return False
        if self.always_run_tier2:
            return True
        return decision.should_escalate

    def audit_call(self, call: CallTrace) -> AuditVerdict:
        """Audit one call synchronously."""
        t0 = time.perf_counter()
        decision = self.tier1.evaluate(call)
        t1 = time.perf_counter()
        tier1_ms = (t1 - t0) * 1000.0

        tier2_result = Tier2Result(violations=[], status=Tier2Status.NOT_REQUIRED)
        tier2_ms = 0.0
        if self._should_run_tier2(decision):
            t2_start = time.perf_counter()
            try:
                tier2_result = self.tier2.score_call(call, decision.trace_state)
            except Exception as exc:
                tier2_result = Tier2Result(
                    violations=[],
                    status=Tier2Status.ERROR,
                    error=f"{type(exc).__name__}: {exc}",
                )
            tier2_ms = (time.perf_counter() - t2_start) * 1000.0

        return self._build_verdict(
            call=call,
            decision=decision,
            tier2_result=tier2_result,
            tier1_ms=tier1_ms,
            tier2_ms=tier2_ms,
        )

    async def audit_batch_async(
        self,
        calls: Sequence[CallTrace],
        num_workers: int = 4,
        max_queue_size: int = 4096,
        max_concurrency: int = 16,
        shed_p2_watermark: float = 0.80,
        circuit_latency_ms: float = 50.0,
        offload_tier2_threads: bool = False,
    ) -> BatchAuditOutput:
        """Audit a batch of calls concurrently using Tier-1 and the Tier-2 queue."""
        t_start = time.perf_counter()
        pool = Tier2WorkerPool(
            evaluator=self.tier2,
            num_workers=num_workers,
            max_queue_size=max_queue_size,
            shed_p2_watermark=shed_p2_watermark,
            circuit_latency_ms=circuit_latency_ms,
            offload_to_threads=offload_tier2_threads,
        )
        await pool.start()
        sem = asyncio.Semaphore(max_concurrency)

        async def _process_one(call: CallTrace) -> AuditVerdict:
            async with sem:
                t0 = time.perf_counter()
                decision = self.tier1.evaluate(call)
                tier1_ms = (time.perf_counter() - t0) * 1000.0

                tier2_result = Tier2Result(violations=[], status=Tier2Status.NOT_REQUIRED)
                tier2_ms = 0.0
                if self._should_run_tier2(decision):
                    t2_0 = time.perf_counter()
                    tier2_result = await pool.submit(
                        call, decision.trace_state, decision.priority
                    )
                    tier2_ms = (time.perf_counter() - t2_0) * 1000.0

                return self._build_verdict(
                    call=call,
                    decision=decision,
                    tier2_result=tier2_result,
                    tier1_ms=tier1_ms,
                    tier2_ms=tier2_ms,
                )

        try:
            verdicts = list(await asyncio.gather(*(_process_one(c) for c in calls)))
        finally:
            await pool.stop()

        chain = AuditChain()
        chain.append_batch(verdicts)
        chain_valid, chain_err = chain.verify()
        wall_sec = time.perf_counter() - t_start

        return BatchAuditOutput(
            verdicts=verdicts,
            audit_chain=chain,
            chain_valid=chain_valid,
            chain_error=chain_err,
            tier2_metrics=pool.metrics,
            wall_time_sec=wall_sec,
        )
