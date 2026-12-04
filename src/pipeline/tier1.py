"""Tier-1 deterministic sieve execution and escalation routing."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

from src.invariants.compiler import CompiledPolicy
from src.invariants.fsm import ComplianceFSMVerifier, Tier1TraceState
from src.models.audit import Severity
from src.models.telemetry import CallTrace

PRIORITY_P0 = 0  # Critical violation, prompt injection, or coercion suspect
PRIORITY_P1 = 1  # Low ASR confidence or long-call semantic drift check
PRIORITY_P2 = 2  # Deterministic baseline random sample


@dataclass(frozen=True)
class Tier1Decision:
    """Output of the Tier-1 fast sieve including Tier-2 escalation routing."""

    trace_state: Tier1TraceState
    should_escalate: bool
    priority: int
    escalation_reason: str


class Tier1Sieve:
    """Sub-millisecond deterministic FSM, PII, grounding, and routing sieve."""

    def __init__(self, policy: CompiledPolicy) -> None:
        self._policy = policy
        self._verifier = ComplianceFSMVerifier(policy)

    def evaluate(self, call: CallTrace) -> Tier1Decision:
        state = self._verifier.verify_tier1(call)
        reasons = list(state.suspicious_escalation_reasons)

        has_critical = any(v.severity == Severity.CRITICAL for v in state.violations)
        has_injection_or_pressure = any(
            r.startswith(("prompt_injection", "pressure_cue", "semantic_risk_token"))
            for r in reasons
        )
        has_low_asr = any(r.startswith("low_asr_conf") for r in reasons)
        has_long_call = any(r.startswith("long_call_drift") for r in reasons)

        if has_injection_or_pressure or has_critical:
            return Tier1Decision(
                trace_state=state,
                should_escalate=True,
                priority=PRIORITY_P0,
                escalation_reason="; ".join(reasons) if reasons else "critical_tier1_flag",
            )
        if has_low_asr or has_long_call:
            return Tier1Decision(
                trace_state=state,
                should_escalate=True,
                priority=PRIORITY_P1,
                escalation_reason="; ".join(reasons),
            )

        # Deterministic hash-based baseline sampling (idempotent across replays)
        sample_cutoff = int(self._policy.thresholds.tier2_random_sample_rate * 1000)
        bucket = zlib.crc32(call.call_id.encode("utf-8")) % 1000
        if bucket < sample_cutoff:
            return Tier1Decision(
                trace_state=state,
                should_escalate=True,
                priority=PRIORITY_P2,
                escalation_reason="deterministic_baseline_sample",
            )

        return Tier1Decision(
            trace_state=state,
            should_escalate=False,
            priority=PRIORITY_P2,
            escalation_reason="",
        )
