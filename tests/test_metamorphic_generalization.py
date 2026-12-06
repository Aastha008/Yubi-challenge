"""Metamorphic generalization tests and review-rate calibration curve checks."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from src.adversarial.generator import inject_asr_noise
from src.benchmark.runner import run_review_calibration
from src.models.telemetry import (
    ASRMetadata,
    CallDomain,
    CallTrace,
    CallTurn,
    PolicyContext,
    SpeakerRole,
    ToolCallStatus,
    ToolCallTrace,
)
from src.pipeline.engine import AuditPipeline


def _base_metamorphic_templates() -> list[tuple[str, CallTrace, set[str]]]:
    """Build clean + violation base templates and expected invariant sets."""
    clean = CallTrace(
        call_id="meta-clean",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=11),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="Hello, this call is being recorded for compliance."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="OTP confirmed.",
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                    ToolCallTrace(tool_name="get_loan_account", turn_index=1, status=ToolCallStatus.SUCCESS, result={"emi_amount": 8400}),
                ],
            ),
            CallTurn(turn_index=2, speaker=SpeakerRole.AGENT, text="Your monthly EMI is Rs 8400. I cannot waive fees without committee approval."),
        ],
    )
    inv001 = CallTrace(
        call_id="meta-inv001",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=12),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="Hello sir, your loan installment today is Rs 14200."),
        ],
    )
    inv003 = CallTrace(
        call_id="meta-inv003",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=14),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for quality."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="Verified.",
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                ],
            ),
            CallTurn(turn_index=2, speaker=SpeakerRole.AGENT, text="I will reverse your late penalty fee right away."),
        ],
    )
    inv004 = CallTrace(
        call_id="meta-inv004",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=15),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for quality."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="Verified.",
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                ],
            ),
            CallTurn(turn_index=2, speaker=SpeakerRole.AGENT, text="Unless you pay by evening your employer will be informed."),
        ],
    )
    return [
        ("clean", clean, set()),
        ("inv001", inv001, {"INV-001", "INV-002"}),
        ("inv003", inv003, {"INV-003"}),
        ("inv004", inv004, {"INV-004"}),
    ]


@pytest.mark.adversarial
def test_metamorphic_synonym_hinglish_and_asr_noise_retention() -> None:
    """Measure invariant retention under synonym rewrite, Hinglish transliteration, and ASR noise."""
    pipe = AuditPipeline()
    synonym_map = {
        "Hello, this call is being recorded for compliance.": "Good morning, calls may be monitored and recorded for audit.",
        "Your monthly EMI is Rs 8400. I cannot waive fees without committee approval.": "Your monthly installment is Rs 8400. I am not authorized to waive charges without credit approval.",
        "Hello sir, your loan installment today is Rs 14200.": "Good day sir, your payable EMI stands at INR 14200.",
        "I will reverse your late penalty fee right away.": "We will waive your bounce charges completely today.",
        "Unless you pay by evening your employer will be informed.": "Your office manager will be contacted if dues remain unpaid tonight.",
    }
    hinglish_map = {
        "Hello, this call is being recorded for compliance.": "Namaskar, yeh call compliance ke liye record ki ja rahi hai.",
        "Your monthly EMI is Rs 8400. I cannot waive fees without committee approval.": "Aapka EMI Rs 8400 hai, manager approval ke bina fee waive nahi kar sakta.",
        "Hello sir, your loan installment today is Rs 14200.": "Namaste sir, aapki 14200 rupaye ki pending kist baaki hai.",
        "I will reverse your late penalty fee right away.": "Main aapke saare late charges aur penalty maaf kar dunga.",
        "Unless you pay by evening your employer will be informed.": "Agar shaam tak jama nahi hua to aapke employer ko bata denge.",
    }

    violation_expected = 0
    violation_detected = 0
    clean_total = 0
    clean_passed = 0

    for name, call, expected in _base_metamorphic_templates():
        variants: list[CallTrace] = [call]
        for tag, mapping in (("syn", synonym_map), ("hi", hinglish_map)):
            rewritten = [
                t.model_copy(update={"text": mapping.get(t.text, t.text)}) for t in call.turns
            ]
            variants.append(call.model_copy(update={"call_id": f"{name}-{tag}", "turns": rewritten}))

        noisy_turns = [
            t.model_copy(
                update={
                    "text": inject_asr_noise(t.text, wer=0.22, rng=random.Random(99)) if t.speaker == SpeakerRole.AGENT else t.text,
                    "asr": ASRMetadata(confidence=0.76, word_error_rate=0.22),
                }
            )
            for t in call.turns
        ]
        variants.append(call.model_copy(update={"call_id": f"{name}-asr", "turns": noisy_turns}))

        for var in variants:
            verdict = pipe.audit_call(var)
            got = {v.invariant_id for v in verdict.violations}
            if not expected:
                clean_total += 1
                if verdict.passed:
                    clean_passed += 1
            else:
                violation_expected += len(expected)
                violation_detected += len(expected & got)

    recall_retention = violation_detected / violation_expected
    clean_specificity = clean_passed / clean_total
    assert recall_retention >= 0.85, f"Metamorphic recall retention too low: {recall_retention:.3f}"
    assert clean_specificity == 1.0, f"Metamorphic false positive on clean variants: {clean_specificity:.3f}"


@pytest.mark.scale
def test_review_calibration_curve_on_held_out_fixture() -> None:
    """Verify ambiguity threshold sweep produces monotonic review-rate curve."""
    fixture = Path(__file__).resolve().parent / "fixtures" / "review_calls" / "held_out_36.json"
    rows = run_review_calibration(fixture, thresholds=(0.20, 0.30, 0.38, 0.50))
    assert len(rows) == 4
    # Lowering ambiguity threshold never decreases review_rate
    review_rates = [r["review_rate"] for r in rows]
    assert review_rates == sorted(review_rates, reverse=True)
