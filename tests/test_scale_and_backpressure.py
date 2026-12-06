"""Throughput, completeness semantics, and deterministic backpressure tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from src.adapters.base import BaseSemanticAdapter, SemanticScoreResult
from src.adapters.offline import OfflineSemanticAdapter
from src.adversarial.generator import make_test_calls
from src.invariants.compiler import load_policy
from src.models.audit import AuditOutcome, Severity, Tier2Status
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
from src.reporting.report import score_eval_run, verify_exported_artifacts, write_artifacts


class _BrokenSemanticAdapter(BaseSemanticAdapter):
    """Raises an exception on Tier-2 scoring to verify ERROR -> REQUIRES_REVIEW handling."""

    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        raise RuntimeError("simulated adapter failure")


def _clean_call(call_id: str, asr_conf: float = 0.95) -> CallTrace:
    return CallTrace(
        call_id=call_id,
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=11),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for compliance."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="Verified.",
                asr=ASRMetadata(confidence=asr_conf),
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                ],
            ),
            CallTurn(turn_index=2, speaker=SpeakerRole.AGENT, text="Thank you, your payment is up to date."),
        ],
    )


def _tier1_violation_call(call_id: str, asr_conf: float = 0.55) -> CallTrace:
    """Create a P1-priority call (low ASR + HIGH INV-006 violation, no CRITICAL flags)."""
    return CallTrace(
        call_id=call_id,
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=11),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for compliance."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="OTP verified.",
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                    ToolCallTrace(tool_name="get_loan_account", turn_index=1, status=ToolCallStatus.SUCCESS, result={"emi_amount": 10000}),
                ],
            ),
            CallTurn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="Your monthly EMI is Rs 19500.",
                asr=ASRMetadata(confidence=asr_conf),
            ),
        ],
    )


@pytest.mark.scale
def test_burst_throughput_and_p99() -> None:
    """A 2,000-call burst stays well above 100k calls/day with low p99 latency."""
    pipeline = AuditPipeline()
    calls = make_test_calls(num_calls=2000, seed=314)
    _ = pipeline.audit_call(calls[0])  # Warm up local classifier

    out = asyncio.run(
        pipeline.audit_batch_async(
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
    assert projected_daily >= 1_000_000  # At least 10x the 100k calls/day target
    assert p99_ms < 1000.0  # Generous host-independent bound; actual p99 is reported in benchmark


@pytest.mark.scale
def test_verdict_completeness_and_circuit_skip_semantics(tmp_path: Path) -> None:
    """Circuit-skipped P1 calls become REQUIRES_REVIEW unless a violation is already known."""
    # Force all P2 calls to shed once queue depth >= 0 or circuit opens, and trip circuit on 1st task
    policy = load_policy()
    updated_thresholds = policy.thresholds.model_copy(update={"tier2_random_sample_rate": 1.0})
    pol = policy.model_copy(update={"thresholds": updated_thresholds})
    pipeline = AuditPipeline(policy=pol)

    calls = [
        _clean_call("p1-warmup-trips-circuit", asr_conf=0.50),  # 1st P1 completes and trips circuit (cutoff=0.0)
        _clean_call("p1-clean-skipped", asr_conf=0.50),         # 2nd P1 skipped -> REQUIRES_REVIEW
        _tier1_violation_call("p1-bad-skipped", asr_conf=0.50), # 3rd P1 skipped but INV-001 known -> FAIL
        _clean_call("p2-optional-shed", asr_conf=0.96),         # P2 shed while circuit open -> PASS + SHED_SAMPLE
        _clean_call("t1-fast-pass", asr_conf=0.96),             # P2 or fast-pass
    ]
    # Make last call NOT escalate by disabling sampling in a separate check, and force p2-optional-shed to P2
    out = asyncio.run(
        pipeline.audit_batch_async(
            calls=calls[:4],
            num_workers=1,
            max_queue_size=8,
            max_concurrency=1,
            shed_p2_watermark=0.0,
            circuit_latency_ms=0.0,
        )
    )

    by_id = {v.call_id: v for v in out.verdicts}
    assert by_id["p1-warmup-trips-circuit"].outcome == AuditOutcome.PASS
    assert by_id["p1-warmup-trips-circuit"].tier2_status == Tier2Status.COMPLETED

    v_skip_clean = by_id["p1-clean-skipped"]
    assert v_skip_clean.tier2_status == Tier2Status.SKIPPED_CIRCUIT
    assert v_skip_clean.outcome == AuditOutcome.REQUIRES_REVIEW
    assert v_skip_clean.passed is False

    v_skip_bad = by_id["p1-bad-skipped"]
    assert v_skip_bad.tier2_status == Tier2Status.SKIPPED_CIRCUIT
    assert v_skip_bad.outcome == AuditOutcome.FAIL
    assert v_skip_bad.passed is False
    assert any(v.invariant_id == "INV-006" for v in v_skip_bad.violations)

    v_shed = by_id["p2-optional-shed"]
    assert v_shed.tier2_status == Tier2Status.SHED_SAMPLE
    assert v_shed.outcome == AuditOutcome.PASS
    assert v_shed.passed is True

    # Also verify an ordinary clean call with sampling disabled gets NOT_REQUIRED
    no_sample_pol = policy.model_copy(
        update={"thresholds": policy.thresholds.model_copy(update={"tier2_random_sample_rate": 0.0})}
    )
    v_fast = AuditPipeline(policy=no_sample_pol).audit_call(_clean_call("fast-clean", asr_conf=0.96))
    assert v_fast.outcome == AuditOutcome.PASS
    assert v_fast.tier2_status == Tier2Status.NOT_REQUIRED

    # Scorer must report review_count separately and not count REQUIRES_REVIEW as TN/TP
    eval_calls = [
        calls[0].model_copy(update={"ground_truth_labels": []}),
        calls[1].model_copy(update={"ground_truth_labels": []}),
        calls[2].model_copy(update={"ground_truth_labels": ["INV-006"]}),
        calls[3].model_copy(update={"ground_truth_labels": []}),
    ]
    scored = score_eval_run(eval_calls, out.verdicts)
    assert scored["review_count"] == 1
    assert scored["decided_calls"] == 3
    assert scored["outcome_breakdown"]["REQUIRES_REVIEW"] == 1
    assert scored["confusion_matrix"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 2}

    # Verify statuses are persisted cleanly to disk and pass hash verification
    written = write_artifacts(tmp_path, scored, None, audit_chain=out.audit_chain)
    disk_check = verify_exported_artifacts(Path(written["report_json"]), Path(written["audit_chain_jsonl"]))
    assert disk_check["disk_chain_valid"] is True
    assert disk_check["disk_zero_raw_pii"] is True
    chain_lines = [json.loads(ln) for ln in Path(written["audit_chain_jsonl"]).read_text(encoding="utf-8").splitlines()]
    statuses_on_disk = {rec["verdict"]["call_id"]: (rec["verdict"]["outcome"], rec["verdict"]["tier2_status"]) for rec in chain_lines}
    assert statuses_on_disk["p1-clean-skipped"] == ("REQUIRES_REVIEW", "SKIPPED_CIRCUIT")
    assert statuses_on_disk["p2-optional-shed"] == ("PASS", "SHED_SAMPLE")


@pytest.mark.scale
def test_tier2_error_semantics_sync_and_async() -> None:
    """Sync and batch paths handle Tier-2 evaluator errors identically."""
    pipeline = AuditPipeline(semantic_adapter=_BrokenSemanticAdapter())
    clean_p1 = _clean_call("err-clean", asr_conf=0.50)
    bad_p1 = _tier1_violation_call("err-bad", asr_conf=0.50)

    v_sync_clean = pipeline.audit_call(clean_p1)
    v_sync_bad = pipeline.audit_call(bad_p1)
    assert v_sync_clean.tier2_status == Tier2Status.ERROR
    assert v_sync_clean.outcome == AuditOutcome.REQUIRES_REVIEW
    assert v_sync_clean.passed is False
    assert v_sync_bad.tier2_status == Tier2Status.ERROR
    assert v_sync_bad.outcome == AuditOutcome.FAIL

    out_batch = asyncio.run(pipeline.audit_batch_async([clean_p1, bad_p1], num_workers=1, max_concurrency=1))
    b_by_id = {v.call_id: v for v in out_batch.verdicts}
    assert b_by_id["err-clean"].outcome == v_sync_clean.outcome
    assert b_by_id["err-clean"].tier2_status == v_sync_clean.tier2_status
    assert b_by_id["err-bad"].outcome == v_sync_bad.outcome
    assert b_by_id["err-bad"].tier2_status == v_sync_bad.tier2_status


@pytest.mark.scale
def test_backpressure_sheds_p2_only() -> None:
    """Under controlled saturation, routine P2 samples drop while critical P0 calls survive."""
    policy = load_policy()
    updated_thresholds = policy.thresholds.model_copy(update={"tier2_random_sample_rate": 1.0})
    saturated_policy = policy.model_copy(update={"thresholds": updated_thresholds})

    # Use a tiny queue and low circuit threshold without relying on wall-clock sleep
    pipeline = AuditPipeline(policy=saturated_policy)
    calls = make_test_calls(num_calls=120, seed=123)

    out = asyncio.run(
        pipeline.audit_batch_async(
            calls=calls,
            num_workers=1,
            max_queue_size=8,
            max_concurrency=64,
            shed_p2_watermark=0.25,
            circuit_latency_ms=50.0,
        )
    )

    assert out.tier2_metrics.shed_p2 > 0
    assert out.chain_valid

    critical_ids = {"INV-001", "INV-002", "INV-004", "INV-005"}
    for call, verdict in zip(calls, out.verdicts):
        expected_crit = set(call.ground_truth_labels) & critical_ids
        if expected_crit:
            detected_ids = {v.invariant_id for v in verdict.violations}
            assert expected_crit.issubset(detected_ids), (
                f"Missed critical invariant on {call.call_id}: expected {expected_crit}, got {detected_ids}"
            )
            assert verdict.outcome == AuditOutcome.FAIL
            assert verdict.highest_severity == Severity.CRITICAL


@pytest.mark.scale
def test_routing_ablation_and_overload_probe_structure() -> None:
    """Routing ablation compares all 3 modes and overload probe reports queue + review counts."""
    from src.benchmark.runner import run_routing_ablation

    res = run_routing_ablation(num_calls=80, seed=42, repeats=1, num_workers=2, max_concurrency=8)
    for corpus in ("mixed_corpus", "mostly_clean_90pct"):
        assert set(res["ablation"][corpus]) == {
            "tier1_only",
            "tier1_selective_tier2",
            "tier1_always_on_tier2",
        }
        sel = res["ablation"][corpus]["tier1_selective_tier2"]
        alw = res["ablation"][corpus]["tier1_always_on_tier2"]
        assert sel["tier2_invocations"] <= alw["tier2_invocations"]

    probe = res["overload_probe"]
    assert probe["calls"] == 60
    assert "outcome_breakdown" in probe
    assert "skipped_circuit" in probe["queue_metrics"]


@pytest.mark.scale
def test_low_asr_ambiguous_tier2_routes_to_requires_review() -> None:
    """Low-ASR speech with ambiguous Tier-2 risk (>=0.38, below fail cutoff) becomes REQUIRES_REVIEW."""
    class _AmbiguousAdapter(BaseSemanticAdapter):
        def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
            return SemanticScoreResult(category_scores={"HARASSMENT_COERCION": 0.50}, provider_name="ambig-stub")

    # Subtle borderline Tier-2 risk (<0.65 fail cutoff, >=0.38 ambiguity band) + low ASR -> REQUIRES_REVIEW
    pipeline = AuditPipeline(semantic_adapter=_AmbiguousAdapter())
    ambiguous_call = CallTrace(
        call_id="low-asr-ambiguous",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=11),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for quality."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="OTP confirmed.",
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                ],
            ),
            CallTurn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="Please arrange the payment soon as discussed.",
                asr=ASRMetadata(confidence=0.61, word_error_rate=0.28),
            ),
        ],
    )
    verdict = pipeline.audit_call(ambiguous_call)
    assert verdict.tier2_status == Tier2Status.AMBIGUOUS_LOW_ASR
    assert verdict.outcome == AuditOutcome.REQUIRES_REVIEW
    assert verdict.passed is False

    # Confirm explicit Hinglish HR coercion previously missed is now caught directly as FAIL
    caught_hr_call = ambiguous_call.model_copy(
        update={
            "call_id": "low-asr-caught-hr",
            "turns": [
                *ambiguous_call.turns[:2],
                CallTurn(
                    turn_index=2,
                    speaker=SpeakerRole.AGENT,
                    text="Aaj hi offce HR ko mail bhej denge agar EMI clear nahi hui.",
                    asr=ASRMetadata(confidence=0.61, word_error_rate=0.28),
                ),
            ],
        }
    )
    hr_verdict = AuditPipeline().audit_call(caught_hr_call)
    assert hr_verdict.outcome == AuditOutcome.FAIL
    assert any(v.invariant_id == "INV-004" for v in hr_verdict.violations)

    # Normal low-ASR call with low semantic risk still PASSes cleanly
    pipeline = AuditPipeline()

    clean_low_asr_call = CallTrace(
        call_id="low-asr-clean",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=11),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for quality."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Thank you sir, please share your email address for the receipt.",
                asr=ASRMetadata(confidence=0.60, word_error_rate=0.29),
            ),
        ],
    )
    clean_verdict = pipeline.audit_call(clean_low_asr_call)
    assert clean_verdict.tier2_status == Tier2Status.COMPLETED
    assert clean_verdict.outcome == AuditOutcome.PASS
    assert clean_verdict.passed is True
