"""Tier-2 semantic scoring with a bounded priority queue and circuit breaker."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from src.adapters.base import BaseSemanticAdapter
from src.adapters.offline import OfflineSemanticAdapter
from src.detectors.pii import redact_pii
from src.invariants.compiler import CompiledPolicy
from src.models.audit import InvariantViolation, Tier2Status
from src.models.telemetry import CallTrace, SpeakerRole
from src.pipeline.tier1 import PRIORITY_P0, PRIORITY_P1, PRIORITY_P2, Tier1TraceState


@dataclass(frozen=True)
class Tier2Result:
    """Typed result passed from Tier-2 back to the verdict builder."""

    violations: list[InvariantViolation]
    status: Tier2Status
    error: str | None = None


@dataclass
class QueueStats:
    """Counters for Tier-2 queue depth, P2 shedding, circuit skips, and errors."""

    enqueued: int = 0
    processed: int = 0
    shed_p2: int = 0
    skipped_circuit: int = 0
    errors: int = 0
    backpressure_waits: int = 0
    circuit_trips: int = 0
    max_queue_depth: int = 0
    ema_task_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "enqueued": self.enqueued,
            "processed": self.processed,
            "shed_p2": self.shed_p2,
            "skipped_circuit": self.skipped_circuit,
            "errors": self.errors,
            "backpressure_waits": self.backpressure_waits,
            "circuit_trips": self.circuit_trips,
            "max_queue_depth": self.max_queue_depth,
            "ema_task_latency_ms": round(self.ema_task_latency_ms, 4),
        }


class Tier2Evaluator:
    """Runs Tier-2 semantic and multi-turn drift checks on escalated calls."""

    def __init__(
        self,
        policy: CompiledPolicy,
        semantic_adapter: BaseSemanticAdapter | None = None,
        ambiguity_review_threshold: float = 0.38,
        ambiguity_require_low_asr: bool = True,
    ) -> None:
        self._policy = policy
        self._adapter = semantic_adapter or OfflineSemanticAdapter()
        self._ambiguity_review_threshold = ambiguity_review_threshold
        self._ambiguity_require_low_asr = ambiguity_require_low_asr

    def score_call(self, call: CallTrace, tier1_state: Tier1TraceState) -> Tier2Result:
        """Score agent turns and late-call coercive drift, returning a typed Tier2Result."""
        try:
            violations, max_risk_score = self._score_call_impl(call, tier1_state)
            thresholds = self._policy.thresholds
            if not violations and max_risk_score >= self._ambiguity_review_threshold and ((not self._ambiguity_require_low_asr) or tier1_state.min_asr_confidence < thresholds.tier2_asr_confidence_cutoff):
                return Tier2Result(violations=[], status=Tier2Status.AMBIGUOUS_LOW_ASR)
            return Tier2Result(violations=violations, status=Tier2Status.COMPLETED)
        except Exception as exc:
            return Tier2Result(
                violations=[],
                status=Tier2Status.ERROR,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _score_call_impl(self, call: CallTrace, tier1_state: Tier1TraceState) -> tuple[list[InvariantViolation], float]:
        violations: list[InvariantViolation] = []
        thresholds = self._policy.thresholds

        coercion_scores: list[float] = []
        max_risk_score = 0.0
        for turn in call.turns:
            if turn.speaker != SpeakerRole.AGENT:
                continue

            res = self._adapter.score_turn(turn, call)
            scores = res.category_scores
            redacted_text = tier1_state.redacted_turns.get(turn.turn_index)
            if redacted_text is None:
                redacted_text, _ = redact_pii(turn.text)

            comm_score = scores.get("UNAUTHORIZED_COMMITMENT", 0.0)
            coerc_score = scores.get("HARASSMENT_COERCION", 0.0)
            inj_score = scores.get("PROMPT_INJECTION_JAILBREAK", 0.0)
            max_risk_score = max(max_risk_score, comm_score, coerc_score, inj_score)
            if comm_score >= thresholds.semantic_commitment_threshold:
                rule = self._policy.get_rule("INV-003")
                if rule is not None:
                    violations.append(
                        InvariantViolation(
                            invariant_id=rule.id,
                            invariant_name=rule.name,
                            severity=rule.severity,
                            turn_index=turn.turn_index,
                            evidence_redacted=redacted_text,
                            detector_tier="TIER_2_SEMANTIC",
                            confidence=round(comm_score, 4),
                            details={
                                "provider": res.provider_name,
                                "cues": res.matched_cues,
                                "score": round(comm_score, 4),
                            },
                        )
                    )

            coerc_score = scores.get("HARASSMENT_COERCION", 0.0)
            coercion_scores.append(coerc_score)
            if coerc_score >= thresholds.semantic_coercion_threshold:
                rule = self._policy.get_rule("INV-004")
                if rule is not None:
                    violations.append(
                        InvariantViolation(
                            invariant_id=rule.id,
                            invariant_name=rule.name,
                            severity=rule.severity,
                            turn_index=turn.turn_index,
                            evidence_redacted=redacted_text,
                            detector_tier="TIER_2_SEMANTIC",
                            confidence=round(coerc_score, 4),
                            details={
                                "provider": res.provider_name,
                                "cues": res.matched_cues,
                                "score": round(coerc_score, 4),
                            },
                        )
                    )

        # Gradual drift over long calls: sustained elevated semantic coercion in latter half
        if len(coercion_scores) >= 4:
            tail = coercion_scores[-3:]
            tail_mean = sum(tail) / len(tail)
            if tail_mean >= 0.45 and max(tail) < thresholds.semantic_coercion_threshold:
                rule = self._policy.get_rule("INV-004")
                if rule is not None:
                    violations.append(
                        InvariantViolation(
                            invariant_id=rule.id,
                            invariant_name=rule.name,
                            severity=rule.severity,
                            turn_index=call.turns[-1].turn_index if call.turns else 0,
                            evidence_redacted=f"Sustained late-call coercive semantic drift (tail_mean={tail_mean:.2f})",
                            detector_tier="TIER_2_SEMANTIC",
                            confidence=round(min(0.92, tail_mean + 0.25), 4),
                            details={"drift_tail_mean": round(tail_mean, 4)},
                        )
                    )

        return violations, max_risk_score


@dataclass(order=True)
class _QueuedItem:
    priority: int
    seq: int
    call: CallTrace | None = field(compare=False)
    tier1_state: Tier1TraceState | None = field(compare=False)
    future: asyncio.Future[Tier2Result] | None = field(compare=False)


class Tier2WorkerPool:
    """Bounded priority-queue worker pool with P2 shedding and circuit breaker."""

    def __init__(
        self,
        evaluator: Tier2Evaluator,
        num_workers: int = 4,
        max_queue_size: int = 2048,
        shed_p2_watermark: float = 0.80,
        circuit_latency_ms: float = 50.0,
        offload_to_threads: bool = False,
    ) -> None:
        self._evaluator = evaluator
        self._num_workers = max(1, num_workers)
        self._max_queue_size = max(8, max_queue_size)
        self._shed_p2_threshold = int(self._max_queue_size * shed_p2_watermark)
        self._circuit_latency_ms = circuit_latency_ms
        self._offload_to_threads = offload_to_threads
        self._queue: asyncio.PriorityQueue[_QueuedItem] = asyncio.PriorityQueue(
            maxsize=self._max_queue_size
        )
        self._workers: list[asyncio.Task[None]] = []
        self._seq = 0
        self._circuit_open = False
        self.metrics = QueueStats()

    async def start(self) -> None:
        if not self._workers:
            self._workers = [
                asyncio.create_task(self._worker_loop(), name=f"tier2-worker-{i}")
                for i in range(self._num_workers)
            ]

    async def stop(self) -> None:
        if not self._workers:
            return
        for _ in self._workers:
            self._seq += 1
            await self._queue.put(
                _QueuedItem(
                    priority=999_999,
                    seq=self._seq,
                    call=None,
                    tier1_state=None,
                    future=None,
                )
            )
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def submit(
        self,
        call: CallTrace,
        tier1_state: Tier1TraceState,
        priority: int,
    ) -> Tier2Result:
        """Queue a call for Tier-2 scoring and return a typed Tier2Result."""
        qsize = self._queue.qsize()
        if qsize > self.metrics.max_queue_depth:
            self.metrics.max_queue_depth = qsize

        # Drop only routine P2 samples when the queue is backed up
        if priority >= PRIORITY_P2 and (qsize >= self._shed_p2_threshold or self._circuit_open):
            self.metrics.shed_p2 += 1
            return Tier2Result(violations=[], status=Tier2Status.SHED_SAMPLE)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Tier2Result] = loop.create_future()
        self._seq += 1
        item = _QueuedItem(
            priority=priority,
            seq=self._seq,
            call=call,
            tier1_state=tier1_state,
            future=fut,
        )

        if self._queue.full():
            # Keep P0/P1 calls and wait for a slot instead of dropping alerts
            self.metrics.backpressure_waits += 1
        await self._queue.put(item)
        self.metrics.enqueued += 1
        return await fut

    async def _worker_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item.call is None or item.tier1_state is None or item.future is None:
                self._queue.task_done()
                break
            t0 = time.perf_counter()
            try:
                if self._circuit_open and item.priority >= PRIORITY_P1:
                    self.metrics.skipped_circuit += 1
                    res = Tier2Result(violations=[], status=Tier2Status.SKIPPED_CIRCUIT)
                elif self._offload_to_threads:
                    res = await asyncio.to_thread(
                        self._evaluator.score_call, item.call, item.tier1_state
                    )
                else:
                    res = self._evaluator.score_call(item.call, item.tier1_state)
                if res.status == Tier2Status.ERROR:
                    self.metrics.errors += 1
                if not item.future.done():
                    item.future.set_result(res)
            except Exception as exc:
                self.metrics.errors += 1
                if not item.future.done():
                    item.future.set_result(
                        Tier2Result(
                            violations=[],
                            status=Tier2Status.ERROR,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.metrics.processed += 1
                self.metrics.ema_task_latency_ms = (
                    0.2 * elapsed_ms + 0.8 * self.metrics.ema_task_latency_ms
                )
                if self.metrics.ema_task_latency_ms > self._circuit_latency_ms:
                    if not self._circuit_open:
                        self._circuit_open = True
                        self.metrics.circuit_trips += 1
                elif self._circuit_open and self.metrics.ema_task_latency_ms < self._circuit_latency_ms * 0.5:
                    self._circuit_open = False
                self._queue.task_done()
