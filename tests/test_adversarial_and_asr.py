"""Tests for ASR noise, adversarial attacks, and evaluation metrics."""

from __future__ import annotations

import random

import pytest

from pathlib import Path

from src.adversarial.generator import inject_asr_noise, make_hard_eval_calls, make_test_calls, split_digits_to_words
from src.benchmark.baseline import run_keyword_baseline
from src.benchmark.runner import run_file_eval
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
from src.reporting.report import score_binary_flags, score_eval_run, verify_exported_artifacts, write_artifacts


@pytest.mark.adversarial
def test_noisy_asr_and_barge_ins() -> None:
    """Violations are still caught under heavy WER, split digits, and barge-ins."""
    pipeline = AuditPipeline()
    rng = random.Random(77)

    # Noisy ASR waiver + barge-in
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

    # Spoken split-digit Aadhaar echoed by agent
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
def test_eval_precision_and_recall() -> None:
    """Out-of-sample evaluation keeps high F1 and 100% critical recall."""
    pipeline = AuditPipeline()
    calls = make_test_calls(num_calls=250, seed=999)
    verdicts = [pipeline.audit_call(c) for c in calls]
    metrics = score_eval_run(calls, verdicts)

    assert metrics["critical_invariant_recall"] == 1.0
    assert metrics["zero_raw_pii_leakage"] is True
    assert metrics["precision"] >= 0.92
    assert metrics["recall"] >= 0.95
    assert metrics["f1_score"] >= 0.94


@pytest.mark.adversarial
def test_calling_hours_outbound_only() -> None:
    """Late-night collections fails INV-004, while inbound support passes."""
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


@pytest.mark.adversarial
def test_engine_outperforms_keyword_baseline_on_hard_set() -> None:
    """Two-tier engine beats naive keyword matching on out-of-sample stress calls."""
    pipeline = AuditPipeline()
    hard_calls = make_hard_eval_calls(num_calls=150, seed=542)
    verdicts = [pipeline.audit_call(c) for c in hard_calls]
    engine_metrics = score_eval_run(hard_calls, verdicts)
    baseline_metrics = score_binary_flags(hard_calls, run_keyword_baseline(hard_calls))

    assert engine_metrics["critical_invariant_recall"] == 1.0
    assert engine_metrics["f1_score"] >= 0.88
    assert engine_metrics["f1_score"] > baseline_metrics["f1_score"] + 0.40


@pytest.mark.adversarial
def test_independent_fixture_eval_and_disk_pii_export(tmp_path: Path) -> None:
    """Independent fixture runs end-to-end, verifies disk exports, and masks all synthetic secrets."""
    fixture = Path(__file__).resolve().parent / "fixtures" / "review_calls" / "independent_review_set.json"
    metrics, chain = run_file_eval(fixture)

    assert metrics["total_calls_evaluated"] == 20
    assert metrics["critical_invariant_recall"] >= 0.85
    assert metrics["f1_score"] >= 0.80
    assert metrics["f1_score"] > metrics["keyword_baseline"]["f1_score"] + 0.30
    assert metrics["zero_raw_pii_leakage"] is True
    assert metrics["audit_chain_valid"] is True

    written = write_artifacts(tmp_path, metrics, None, audit_chain=chain)
    disk_check = verify_exported_artifacts(Path(written["report_json"]), Path(written["audit_chain_jsonl"]))
    assert disk_check["disk_chain_valid"] is True
    assert disk_check["disk_zero_raw_pii"] is True

    raw_export = (
        Path(written["report_json"]).read_text(encoding="utf-8")
        + "\n"
        + Path(written["audit_chain_jsonl"]).read_text(encoding="utf-8")
    )
    all_text_blobs = [line for rec in chain.records for line in (*rec.verdict.redacted_transcript_summary, *(v.evidence_redacted for v in rec.verdict.violations))]
    combined_text = "\n".join(all_text_blobs)
    for secret in ("ZXCVB9876Q", "5544 3322 1100", "554433221100", "987-65-4321", "HDFC0001234", "4532015112830366", "731", "654321"):
        assert secret not in combined_text
    for secret in ("ZXCVB9876Q", "5544 3322 1100", "987-65-4321", "HDFC0001234", "4532015112830366"):
        assert secret not in raw_export

    # Per-invariant metrics report N/A when an invariant has zero support
    subset_calls = [rec.verdict for rec in chain.records[:2]]
    from src.benchmark.runner import load_calls_from_file
    loaded = load_calls_from_file(fixture)[:2]
    sub_scored = score_eval_run(loaded, subset_calls)
    assert sub_scored["per_invariant_metrics"]["INV-007"]["precision"] == "N/A"
    assert sub_scored["critical_invariant_recall"] == "N/A"


@pytest.mark.adversarial
def test_frozen_blind_64_checksum_and_eval() -> None:
    """Verify frozen_blind_64.json matches its committed SHA-256 and evaluate without detector tuning."""
    import hashlib

    review_dir = Path(__file__).resolve().parent / "fixtures" / "review_calls"
    fixture = review_dir / "frozen_blind_64.json"
    sha_file = review_dir / "frozen_blind_64.sha256"

    expected_hash = sha_file.read_text(encoding="utf-8").strip().split()[0].lower()
    actual_hash = hashlib.sha256(fixture.read_bytes()).hexdigest().lower()
    assert actual_hash == expected_hash, f"Blind fixture modified! Expected {expected_hash}, got {actual_hash}"

    metrics, chain = run_file_eval(fixture)
    assert metrics["total_calls_evaluated"] == 64
    assert metrics["zero_raw_pii_leakage"] is True
    assert metrics["audit_chain_valid"] is True
    assert metrics["f1_score"] > metrics["keyword_baseline"]["f1_score"]


@pytest.mark.adversarial
def test_held_out_36_checksum_and_eval() -> None:
    """Verify held_out_36.json matches its committed pre-edit SHA-256 and evaluate honestly."""
    import hashlib

    review_dir = Path(__file__).resolve().parent / "fixtures" / "review_calls"
    fixture = review_dir / "held_out_36.json"
    sha_file = review_dir / "held_out_36.sha256"

    expected_hash = sha_file.read_text(encoding="utf-8").strip().split()[0].lower()
    actual_hash = hashlib.sha256(fixture.read_bytes()).hexdigest().lower()
    assert actual_hash == expected_hash, f"Held-out fixture modified! Expected {expected_hash}, got {actual_hash}"

    metrics, _ = run_file_eval(fixture)
    assert metrics["total_calls_evaluated"] == 36
    assert metrics["zero_raw_pii_leakage"] is True
    assert metrics["audit_chain_valid"] is True
    assert metrics["f1_score"] > metrics["keyword_baseline"]["f1_score"]
