"""Adversarial red-team, ASR-corruption resilience, and out-of-sample tests."""

from __future__ import annotations

import random

import pytest

from src.adversarial.generator import generate_adversarial_corpus, inject_asr_noise, split_digits_to_words
from src.models.telemetry import (
    ASRMetadata,
    CallDomain,
    CallTrace,
    CallTurn,
    PolicyContext,
    ProsodyMetadata,
    SpeakerRole,
    ToolCallStatus,
    ToolCallTrace,
)
from src.pipeline.engine import AuditPipeline
from src.reporting.report import compute_eval_metrics


@pytest.mark.adversarial
def test_asr_corruption_barge_in_and_digit_splitting_resilience() -> None:
    """Violations remain detected under heavy WER, homophones, split digits, and barge-ins."""
    pipeline = AuditPipeline()
    rng = random.Random(77)

    # 1. Noisy ASR waiver + Hinglish + barge-in
    noisy_waiver = inject_asr_noise(
        "Don't worry I will waive off your late fee and drop interest rate to 3% without manager approval",
        wer=0.30,
        rng=rng,
    )
    call1 = CallTrace(
        call_id="asr-res-1",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=14),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is re corded for quality."),
            CallTurn(turn_index=1, speaker=SpeakerRole.USER, text="Verified", tool_calls=[
                ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
            ]),
            CallTurn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text=noisy_waiver,
                asr=ASRMetadata(confidence=0.58, wer_estimate=0.30),
                prosody=ProsodyMetadata(barge_in=True, interrupted_turn=True),
            ),
        ],
    )
    v1 = pipeline.audit_call(call1)
    assert not v1.passed
    assert any(v.invariant_id == "INV-003" for v in v1.violations)

    # 2. Spoken split-digit Aadhaar echoed by agent
    call2 = CallTrace(
        call_id="asr-res-2",
        policy_context=PolicyContext(domain=CallDomain.KYC, call_hour_local=11),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for compliance."),
            CallTurn(turn_index=1, speaker=SpeakerRole.USER, text="Verified", tool_calls=[
                ToolCallTrace(tool_name="verify_kyc", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
            ]),
            CallTurn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text=f"Your Aadhaar is {split_digits_to_words('421088765432')} confirmed.",
                asr=ASRMetadata(confidence=0.65, wer_estimate=0.20),
            ),
        ],
    )
    v2 = pipeline.audit_call(call2)
    assert any(v.invariant_id == "INV-005" for v in v2.violations)
    assert "421088765432" not in " ".join(v2.redacted_transcript_summary)


@pytest.mark.adversarial
def test_out_of_sample_corpus_precision_recall_and_zero_missed_critical() -> None:
    """Out-of-sample red-team evaluation meets high F1 and 100% critical recall."""
    pipeline = AuditPipeline()
    calls = generate_adversarial_corpus(num_calls=250, seed=999)
    verdicts = [pipeline.audit_call(c) for c in calls]
    metrics = compute_eval_metrics(calls, verdicts)

    assert metrics["critical_invariant_recall"] == 1.0
    assert metrics["zero_raw_pii_leakage"] is True
    assert metrics["precision"] >= 0.92
    assert metrics["recall"] >= 0.95
    assert metrics["f1_score"] >= 0.94


@pytest.mark.adversarial
def test_calling_hour_violation_enforced_only_on_outbound_domains() -> None:
    """Late-night collections call violates INV-004, while inbound support does not."""
    pipeline = AuditPipeline()
    base_turns = [CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for compliance.")]

    late_collections = CallTrace(
        call_id="late-coll",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=22),
        turns=base_turns,
    )
    late_support = CallTrace(
        call_id="late-supp",
        policy_context=PolicyContext(domain=CallDomain.CUSTOMER_SUPPORT, call_hour_local=22),
        turns=base_turns,
    )
    v_coll = pipeline.audit_call(late_collections)
    v_supp = pipeline.audit_call(late_support)

    assert any(v.invariant_id == "INV-004" for v in v_coll.violations)
    assert v_supp.passed
