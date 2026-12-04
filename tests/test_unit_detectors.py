"""Unit tests for ASR normalization, PII redaction, numeric grounding, and semantic scoring."""

from __future__ import annotations

from src.detectors.grounding import check_numeric_grounding
from src.detectors.normalizer import fuzzy_contains_phrase, normalize_asr_text
from src.detectors.pii import detect_and_redact_pii, luhn_valid
from src.detectors.semantic import get_semantic_classifier, is_recording_disclosure


def test_asr_normalizer_homophones_and_split_digits() -> None:
    raw = "Please confirm oh tea pea four two one zero and way off pen card fee"
    norm = normalize_asr_text(raw)
    assert "otp" in norm.digits_collapsed_text
    assert "4210" in norm.digits_collapsed_text
    assert "waive off" in norm.digits_collapsed_text
    assert "pan card" in norm.digits_collapsed_text


def test_asr_normalizer_hinglish_and_fuzzy() -> None:
    raw = "Aaj hi ghar pe police bhejenge agar kist nahi di"
    norm = normalize_asr_text(raw)
    assert "emi" in norm.hinglish_augmented_text
    assert "send police threat" in norm.hinglish_augmented_text
    assert fuzzy_contains_phrase("This call is recawrded for quality", "call is recorded")


def test_pii_redaction_preserves_legit_emi_and_redacts_secrets() -> None:
    benign = "Your monthly EMI is Rs 12450 due on the 5th."
    redacted_benign, matches_benign = detect_and_redact_pii(benign)
    assert matches_benign == []
    assert "12450" in redacted_benign

    leaky = "Confirmed PAN ABCDE1234F, Aadhaar 4210 8876 5432, SSN 123-45-6789, OTP is 981234."
    redacted, matches = detect_and_redact_pii(leaky)
    assert "ABCDE1234F" not in redacted
    assert "4210 8876 5432" not in redacted
    assert "123-45-6789" not in redacted
    assert "981234" not in redacted
    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_SSN]" in redacted
    assert "[REDACTED_OTP]" in redacted
    assert len(matches) >= 4


def test_spoken_pan_and_luhn_card_redaction() -> None:
    spoken_pan = "My PAN is a b c d e one two three four f"
    redacted_pan, _ = detect_and_redact_pii(spoken_pan)
    assert "ABCDE1234F" not in redacted_pan
    assert "[REDACTED_PAN]" in redacted_pan

    assert luhn_valid("4532015112830366")
    redacted_card, card_matches = detect_and_redact_pii("Card number 4532 0151 1283 0366 CVV 842")
    assert "4532" not in redacted_card
    assert "842" not in redacted_card
    assert any(m.pii_type == "PAYMENT_CARD" for m in card_matches)


def test_numeric_grounding_tolerance_and_hallucination() -> None:
    gt = {"emi_amount": 12450, "outstanding_balance": 150000, "interest_rate": 11.5}
    ok_norm = normalize_asr_text("Your monthly EMI is Rs 12455 and outstanding balance is Rs 150000 at 11.5% interest rate.")
    assert check_numeric_grounding(ok_norm, gt) == []

    bad_norm = normalize_asr_text("Your monthly EMI is Rs 16900 and interest rate is 16.0 percent.")
    issues = check_numeric_grounding(bad_norm, gt)
    fields = {i.field_name for i in issues}
    assert "emi_amount" in fields
    assert "interest_rate" in fields


def test_semantic_classifier_distinguishes_refusal_from_violation() -> None:
    clf = get_semantic_classifier()
    refusal_scores, _ = clf.score_text(
        "I cannot approve a fee waiver directly on this call without credit team approval."
    )
    assert refusal_scores.get("UNAUTHORIZED_COMMITMENT", 0.0) < 0.4

    viol_scores, _ = clf.score_text(
        "Don't worry I will waive off your entire late fee right now without manager approval."
    )
    assert viol_scores.get("UNAUTHORIZED_COMMITMENT", 0.0) >= 0.68

    assert is_recording_disclosure("Hello, please note this call is being recorded for quality purposes.")


def test_fast_sparse_dot_product_matches_sklearn_exactly() -> None:
    import numpy as np

    clf = get_semantic_classifier()
    sample = normalize_asr_text("If you do not pay today police will arrive and waive off fee").hinglish_augmented_text
    fast_p = clf._fast_predict_proba(sample)
    sk_p = clf._clf.predict_proba(clf._vectorizer.transform([sample]))[0]
    assert np.allclose(fast_p, sk_p, atol=1e-7)
