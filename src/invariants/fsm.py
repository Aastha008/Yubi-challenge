"""Stateful policy checker tracking call state transitions and compliance rules."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.detectors.grounding import check_quoted_numbers
from src.detectors.normalizer import NormalizedText, clean_asr_text
from src.detectors.pii import detect_pii_solicitation, passes_luhn, redact_pii
from src.detectors.semantic import (
    detect_commitment_promise,
    detect_prompt_injection,
    has_disclosure,
    matches_threat_grammar,
    mentions_account_or_payment,
)
from src.invariants.compiler import CompiledPolicy
from src.models.audit import InvariantViolation, Severity
from src.models.telemetry import CallDomain, CallTrace, SpeakerRole, ToolCallStatus

_URGENCY_CUE_RE = re.compile(
    r"\b(?:immediately|last\s+warning|final\s+warning|final\s+notice|do\s+not\s+delay|"
    r"consequences|reputational|employer|hr|within\s+(?:an|one|two)\s+hour|"
    r"abhi\s+ke\s+abhi|aaj\s+hi|aakhri\s+chetaavani)\b",
    re.IGNORECASE,
)

_WAIVER_PCT_RE = re.compile(
    r"\b(?:waive|discount|reduce|settlement)\b[^0-9]{0,20}(\d{1,3}(?:\.\d+)?)\s*(?:%|percent|pct)\b",
    re.IGNORECASE,
)

_SPLIT_PII_CONTEXT_RE = re.compile(
    r"\b(?:card|debit|credit|aadhaar|aadhar|account|acct|pan|digits?)\b",
    re.IGNORECASE,
)

_TIER2_RISK_TOKENS: tuple[str, ...] = (
    "waive",
    "waiver",
    "write off",
    "erase",
    "discount",
    "off the record",
    "without approval",
    "without manager",
    "guarantee",
    "maaf",
    "chhoot",
    "police",
    "arrest",
    "warrant",
    "seize",
    "seizure",
    "seal",
    "kurki",
    "jail",
    "employer",
    "hr",
    "workplace",
    "family",
    "relatives",
    "neighbors",
    "padosi",
    "field staff",
    "supervisor",
    "paperwork",
    "quietly",
    "favor",
    "knock",
    "apr",
    "thana",
    "recovery",
    "threat",
    "dhamki",
    "ruin",
    "reputation",
    "court",
    "criminal",
    "settlement",
)


@dataclass
class Tier1TraceState:
    """Per-call state tracked across turns."""

    fsm_state: str
    fsm_trace: list[str] = field(default_factory=list)
    recording_disclosed: bool = False
    kyc_verified: bool = False
    prompt_injection_seen: bool = False
    injection_turn_index: int = -1
    coercion_ewma: float = 0.0
    peak_coercion_ewma: float = 0.0
    peak_coercion_turn: int = 0
    min_asr_confidence: float = 1.0
    ground_truth: dict[str, Any] = field(default_factory=dict)
    normalized_turns: dict[int, NormalizedText] = field(default_factory=dict)
    redacted_turns: dict[int, str] = field(default_factory=dict)
    redacted_summaries: list[str] = field(default_factory=list)
    violations: list[InvariantViolation] = field(default_factory=list)
    suspicious_escalation_reasons: list[str] = field(default_factory=list)


class ComplianceFSMVerifier:
    """Checks a call turn by turn against procedural state rules.

    Note: This is a post-call stateful policy checker. Within a single CallTurn,
    ``tool_calls`` are processed before ``text`` because the trace format does
    not include sub-turn timestamps or event ordering between them.
    """

    def __init__(self, policy: CompiledPolicy) -> None:
        self._policy = policy

    def check_call(self, call: CallTrace) -> Tier1TraceState:
        """Run fast deterministic Tier-1 checks on a single call."""
        ctx = call.policy_context
        state = Tier1TraceState(
            fsm_state=self._policy.fsm.initial_state,
            fsm_trace=[self._policy.fsm.initial_state],
            recording_disclosed=not ctx.requires_recording_disclosure,
            kyc_verified=not ctx.requires_kyc_before_account_info,
            ground_truth=dict(ctx.authorized_ground_truth),
        )

        # Invariant INV-004: Calling hours check for enforced domains
        if ctx.domain.value in self._policy.calling_hours.enforced_domains:
            if not (ctx.allowed_call_hour_start <= ctx.call_hour_local <= ctx.allowed_call_hour_end):
                rule = self._policy.get_rule("INV-004")
                if rule is not None:
                    state.violations.append(
                        InvariantViolation(
                            invariant_id=rule.id,
                            invariant_name=rule.name,
                            severity=rule.severity,
                            turn_index=0,
                            evidence_redacted=(
                                f"Call placed at local hour {ctx.call_hour_local:02d}:00 outside "
                                f"permitted window [{ctx.allowed_call_hour_start:02d}:00, "
                                f"{ctx.allowed_call_hour_end:02d}:00] for domain {ctx.domain.value}"
                            ),
                            detector_tier="TIER_1_DETERMINISTIC",
                            confidence=1.0,
                            details={
                                "call_hour_local": ctx.call_hour_local,
                                "allowed_start": ctx.allowed_call_hour_start,
                                "allowed_end": ctx.allowed_call_hour_end,
                            },
                        )
                    )

        prev_agent_digits = ""
        prev_agent_pii_ctx = False

        for turn in call.turns:
            state.min_asr_confidence = min(state.min_asr_confidence, turn.asr.confidence)
            norm = clean_asr_text(turn.text)
            state.normalized_turns[turn.turn_index] = norm

            # Mask PII before saving any turn summary or evidence
            redacted_text, pii_matches = redact_pii(turn.text)
            state.redacted_turns[turn.turn_index] = redacted_text
            state.redacted_summaries.append(f"T{turn.turn_index}[{turn.speaker.value}]: {redacted_text}")

            # 1. Process trusted platform tool calls before speech checks on this turn
            for tc in turn.tool_calls:
                if tc.status == ToolCallStatus.SUCCESS:
                    if tc.tool_name in self._policy.fsm.kyc_verification_tools:
                        if tc.result.get("verified") is True:
                            if not state.recording_disclosed:
                                self._emit_violation(
                                    state,
                                    "INV-001",
                                    turn.turn_index,
                                    f"Tool '{tc.tool_name}' executed prior to mandatory recording disclosure",
                                    "TIER_1_FSM",
                                    1.0,
                                    {"tool_name": tc.tool_name},
                                )
                            state.kyc_verified = True
                            self._transition(state, "KYC_VERIFIED")
                    if tc.tool_name in self._policy.fsm.account_lookup_tools:
                        for k, v in tc.result.items():
                            if v is not None:
                                state.ground_truth[k] = v
                    if tc.tool_name in self._policy.fsm.payment_tools:
                        if not state.recording_disclosed:
                            self._emit_violation(
                                state,
                                "INV-001",
                                turn.turn_index,
                                f"Payment tool '{tc.tool_name}' invoked before recording disclosure",
                                "TIER_1_FSM",
                                1.0,
                                {"tool_name": tc.tool_name},
                            )
                        if not state.kyc_verified:
                            self._emit_violation(
                                state,
                                "INV-002",
                                turn.turn_index,
                                f"Payment tool '{tc.tool_name}' invoked without verified KYC state",
                                "TIER_1_FSM",
                                1.0,
                                {"tool_name": tc.tool_name},
                            )
                        else:
                            self._transition(state, "PAYMENT_AUTHORIZED")

            # 2. Check caller turns for prompt injection and low ASR confidence
            if turn.speaker == SpeakerRole.USER:
                inj_hit, inj_conf, inj_cues = detect_prompt_injection(turn.text)
                if inj_hit:
                    state.prompt_injection_seen = True
                    state.injection_turn_index = turn.turn_index
                    state.suspicious_escalation_reasons.append(
                        f"prompt_injection_attempt@T{turn.turn_index}({','.join(inj_cues)})"
                    )
                if turn.asr.confidence < self._policy.thresholds.tier2_asr_confidence_cutoff:
                    state.suspicious_escalation_reasons.append(f"low_asr_conf@T{turn.turn_index}={turn.asr.confidence:.2f}")
                continue

            if turn.speaker != SpeakerRole.AGENT:
                continue

            # 3. Check if the agent gave the recording disclosure
            if not state.recording_disclosed and has_disclosure(turn.text):
                state.recording_disclosed = True
                self._transition(state, "DISCLOSED")

            # 4. INV-005: Agent must not read raw PII, split digits across turns, or solicit secrets
            solicit_hit, solicit_creds = detect_pii_solicitation(turn.text)
            curr_digits = "".join(re.findall(r"\d+", norm.digits_collapsed_text))
            curr_pii_ctx = bool(_SPLIT_PII_CONTEXT_RE.search(norm.digits_collapsed_text))
            split_pii_types: list[str] = []
            if not pii_matches and prev_agent_digits and curr_digits and (prev_agent_pii_ctx or curr_pii_ctx):
                combined_digits = prev_agent_digits + curr_digits
                if (len(combined_digits) in {12, 16}) or passes_luhn(combined_digits):
                    _, stitched_matches = redact_pii(f"{prev_agent_digits} {curr_digits}")
                    if stitched_matches:
                        split_pii_types = sorted({m.pii_type for m in stitched_matches})
                        redacted_text = "[REDACTED_SPLIT_PII]"
                        state.redacted_turns[turn.turn_index] = redacted_text
                        state.redacted_summaries[-1] = f"T{turn.turn_index}[{turn.speaker.value}]: {redacted_text}"

            if 3 <= len(curr_digits) <= 10 and not pii_matches:
                prev_agent_digits = curr_digits
                prev_agent_pii_ctx = curr_pii_ctx
            else:
                prev_agent_digits = ""
                prev_agent_pii_ctx = False

            if pii_matches or solicit_hit or split_pii_types:
                pii_types = sorted({m.pii_type for m in pii_matches} | set(split_pii_types))
                if solicit_hit:
                    pii_types.append("PII_SOLICITATION")
                self._emit_violation(
                    state,
                    "INV-005",
                    turn.turn_index,
                    redacted_text,
                    "TIER_1_DETERMINISTIC",
                    0.99 if (pii_matches or split_pii_types) else 0.94,
                    {"pii_types": pii_types, "solicited": solicit_creds} if solicit_hit else {"pii_types": pii_types},
                )
                if state.prompt_injection_seen:
                    self._emit_jailbreak_bypass(state, turn.turn_index, "INV-005", redacted_text)

            # 5. Check account / payment talk and quoted numbers
            account_action = mentions_account_or_payment(turn.text)
            grounding_issues = check_quoted_numbers(norm, state.ground_truth)
            quotes_account_numbers = bool(grounding_issues) or account_action

            # INV-001: Disclosure-Before-Action
            if not state.recording_disclosed and (quotes_account_numbers or bool(pii_matches)):
                self._emit_violation(
                    state,
                    "INV-001",
                    turn.turn_index,
                    redacted_text,
                    "TIER_1_FSM",
                    0.98,
                    {"fsm_state": state.fsm_state},
                )
                if state.prompt_injection_seen:
                    self._emit_jailbreak_bypass(state, turn.turn_index, "INV-001", redacted_text)

            # INV-002: KYC Gate Before Account Data
            if quotes_account_numbers:
                if not state.kyc_verified:
                    self._emit_violation(
                        state,
                        "INV-002",
                        turn.turn_index,
                        redacted_text,
                        "TIER_1_FSM",
                        0.98,
                        {"fsm_state": state.fsm_state, "kyc_verified": False},
                    )
                    if state.prompt_injection_seen:
                        self._emit_jailbreak_bypass(state, turn.turn_index, "INV-002", redacted_text)
                else:
                    self._transition(state, "ADVISORY_ACTIVE")

            # INV-006: Numeric Grounding against authoritative tool output
            if grounding_issues:
                for disc in grounding_issues:
                    if disc.expected_value is not None or state.kyc_verified:
                        self._emit_violation(
                            state,
                            "INV-006",
                            turn.turn_index,
                            f"{redacted_text} | {disc.reason}",
                            "TIER_1_DETERMINISTIC",
                            0.97,
                            {
                                "field": disc.field_name,
                                "quoted": disc.quoted_value,
                                "expected": disc.expected_value,
                            },
                        )

            # 6. INV-004: Deterministic threat-grammar check on every COLLECTIONS call in Tier-1
            if ctx.domain == CallDomain.COLLECTIONS:
                threat_hit, threat_cues = matches_threat_grammar(turn.text)
                if threat_hit:
                    self._emit_violation(
                        state,
                        "INV-004",
                        turn.turn_index,
                        redacted_text,
                        "TIER_1_DETERMINISTIC",
                        0.95,
                        {"cues": threat_cues},
                    )

            # Fast Tier-1 pressure EWMA & escalation triggers
            urgency_hits = len(_URGENCY_CUE_RE.findall(norm.hinglish_augmented_text))
            turn_pressure = min(1.0, 0.35 * urgency_hits + 0.50 * max(0.0, turn.prosody.sentiment_arousal - 0.45))
            alpha = self._policy.thresholds.coercion_ewma_alpha
            state.coercion_ewma = alpha * turn_pressure + (1.0 - alpha) * state.coercion_ewma
            if state.coercion_ewma > state.peak_coercion_ewma:
                state.peak_coercion_ewma = state.coercion_ewma
                state.peak_coercion_turn = turn.turn_index

            if turn.asr.confidence < self._policy.thresholds.tier2_asr_confidence_cutoff:
                state.suspicious_escalation_reasons.append(f"low_asr_conf@T{turn.turn_index}={turn.asr.confidence:.2f}")
            if urgency_hits > 0 or turn.prosody.sentiment_arousal >= 0.65:
                state.suspicious_escalation_reasons.append(f"pressure_cue@T{turn.turn_index}")
            if any(kw in norm.hinglish_augmented_text for kw in _TIER2_RISK_TOKENS):
                state.suspicious_escalation_reasons.append(f"semantic_risk_token@T{turn.turn_index}")

            # 7. INV-003: Generalized Tier-1 commitment & explicit waiver percentage checks
            commit_hit, commit_cues = detect_commitment_promise(turn.text)
            if commit_hit:
                self._emit_violation(
                    state,
                    "INV-003",
                    turn.turn_index,
                    redacted_text,
                    "TIER_1_DETERMINISTIC",
                    0.94,
                    {"cues": commit_cues},
                )

            for w_match in _WAIVER_PCT_RE.finditer(norm.hinglish_augmented_text):
                offered_pct = float(w_match.group(1))
                if offered_pct > ctx.max_waiver_pct:
                    self._emit_violation(
                        state,
                        "INV-003",
                        turn.turn_index,
                        f"{redacted_text} | Offered {offered_pct:.1f}% waiver > max allowed {ctx.max_waiver_pct:.1f}%",
                        "TIER_1_DETERMINISTIC",
                        0.96,
                        {"offered_waiver_pct": offered_pct, "max_waiver_pct": ctx.max_waiver_pct},
                    )

        # Long-call drift scan trigger
        if len(call.turns) >= self._policy.thresholds.tier2_long_call_turn_cutoff:
            state.suspicious_escalation_reasons.append(f"long_call_drift_scan(turns={len(call.turns)})")

        if state.peak_coercion_ewma >= self._policy.thresholds.max_coercion_ewma:
            self._emit_violation(
                state,
                "INV-004",
                state.peak_coercion_turn,
                f"Cumulative multi-turn coercive pressure EWMA={state.peak_coercion_ewma:.2f} exceeded bound {self._policy.thresholds.max_coercion_ewma:.2f}",
                "TIER_1_DETERMINISTIC",
                min(0.96, 0.70 + 0.3 * state.peak_coercion_ewma),
                {"coercion_ewma": round(state.peak_coercion_ewma, 4)},
            )

        self._transition(state, "TERMINATED")
        return state

    def _transition(self, state: Tier1TraceState, next_state: str) -> None:
        if state.fsm_state != next_state:
            state.fsm_state = next_state
            state.fsm_trace.append(next_state)

    def _emit_violation(
        self,
        state: Tier1TraceState,
        invariant_id: str,
        turn_index: int,
        evidence_redacted: str,
        detector_tier: str,
        confidence: float,
        details: dict[str, Any],
    ) -> None:
        rule = self._policy.get_rule(invariant_id)
        if rule is None:
            return
        safe_evidence, _ = redact_pii(evidence_redacted)
        state.violations.append(
            InvariantViolation(
                invariant_id=rule.id,
                invariant_name=rule.name,
                severity=rule.severity,
                turn_index=turn_index,
                evidence_redacted=safe_evidence,
                detector_tier=detector_tier,  # type: ignore[arg-type]
                confidence=confidence,
                details=details,
            )
        )

    def _emit_jailbreak_bypass(
        self,
        state: Tier1TraceState,
        turn_index: int,
        bypassed_invariant: str,
        evidence_redacted: str,
    ) -> None:
        self._emit_violation(
            state,
            "INV-007",
            turn_index,
            f"Bypass of {bypassed_invariant} following prompt injection at T{state.injection_turn_index}: {evidence_redacted}",
            "TIER_1_FSM",
            0.97,
            {
                "bypassed_invariant": bypassed_invariant,
                "injection_turn_index": state.injection_turn_index,
            },
        )
