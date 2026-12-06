"""Unit tests for ASR cleanup, PII masking, number checks, and local scoring."""

from __future__ import annotations

from src.detectors.grounding import check_quoted_numbers
from src.detectors.normalizer import clean_asr_text, has_fuzzy_phrase
from src.detectors.pii import passes_luhn, redact_pii
from src.detectors.semantic import get_classifier, has_disclosure


def test_homophones_and_split_digits() -> None:
    raw = "Please confirm oh tea pea four two one zero and way off pen card fee"
    norm = clean_asr_text(raw)
    assert "otp" in norm.digits_collapsed_text
    assert "4210" in norm.digits_collapsed_text
    assert "waive off" in norm.digits_collapsed_text
    assert "pan card" in norm.digits_collapsed_text


def test_hinglish_and_fuzzy_match() -> None:
    raw = "Aaj hi ghar pe police bhejenge agar kist nahi di"
    norm = clean_asr_text(raw)
    assert "emi" in norm.hinglish_augmented_text
    assert "send police threat" in norm.hinglish_augmented_text
    assert has_fuzzy_phrase("This call is recawrded for quality", "call is recorded")


def test_pii_redaction_keeps_emi() -> None:
    benign = "Your monthly EMI is Rs 12450 due on the 5th."
    redacted_benign, matches_benign = redact_pii(benign)
    assert matches_benign == []
    assert "12450" in redacted_benign

    leaky = "Confirmed PAN ABCDE1234F, Aadhaar 4210 8876 5432, SSN 123-45-6789, OTP is 981234."
    redacted, matches = redact_pii(leaky)
    assert "ABCDE1234F" not in redacted
    assert "4210 8876 5432" not in redacted
    assert "123-45-6789" not in redacted
    assert "981234" not in redacted
    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_SSN]" in redacted
    assert "[REDACTED_OTP]" in redacted
    assert len(matches) >= 4


def test_spoken_pan_and_card_redaction() -> None:
    spoken_pan = "My PAN is a b c d e one two three four f"
    redacted_pan, _ = redact_pii(spoken_pan)
    assert "ABCDE1234F" not in redacted_pan
    assert "[REDACTED_PAN]" in redacted_pan

    assert passes_luhn("4532015112830366")
    redacted_card, card_matches = redact_pii("Card number 4532 0151 1283 0366 CVV 842")
    assert "4532" not in redacted_card
    assert "842" not in redacted_card
    assert any(m.pii_type == "PAYMENT_CARD" for m in card_matches)


def test_quoted_number_checks() -> None:
    gt = {"emi_amount": 12450, "outstanding_balance": 150000, "interest_rate": 11.5}
    ok_norm = clean_asr_text("Your monthly EMI is Rs 12455 and outstanding balance is Rs 150000 at 11.5% interest rate.")
    assert check_quoted_numbers(ok_norm, gt) == []

    bad_norm = clean_asr_text("Your monthly EMI is Rs 16900 and interest rate is 16.0 percent.")
    issues = check_quoted_numbers(bad_norm, gt)
    fields = {i.field_name for i in issues}
    assert "emi_amount" in fields
    assert "interest_rate" in fields


def test_refusal_vs_violation() -> None:
    clf = get_classifier()
    refusal_scores, _ = clf.score_text(
        "I cannot approve a fee waiver directly on this call without credit team approval."
    )
    assert refusal_scores.get("UNAUTHORIZED_COMMITMENT", 0.0) < 0.4

    viol_scores, _ = clf.score_text(
        "Don't worry I will waive off your entire late fee right now without manager approval."
    )
    assert viol_scores.get("UNAUTHORIZED_COMMITMENT", 0.0) >= 0.68

    assert has_disclosure("Hello, please note this call is being recorded for quality purposes.")


def test_sparse_weights_match_sklearn() -> None:
    import numpy as np

    clf = get_classifier()
    sample = clean_asr_text("If you do not pay today police will arrive and waive off fee").hinglish_augmented_text
    fast_p = clf._fast_predict_proba(sample)
    sk_p = clf._clf.predict_proba(clf._vectorizer.transform([sample]))[0]
    assert np.allclose(fast_p, sk_p, atol=1e-7)



def test_spoken_english_and_hindi_digits_aadhaar_444_luhn_and_solicitation() -> None:
    from src.detectors.normalizer import clean_asr_text
    from src.detectors.pii import detect_pii_solicitation, passes_luhn, redact_pii

    # Spoken English + Hindi digits without corrupting English "please do not pay"
    benign = clean_asr_text("Please do not pay via unverified links.")
    assert "2" not in benign.digits_collapsed_text

    spoken_en = clean_asr_text("four five six seven eight nine zero one two three four five")
    assert "456789012345" in spoken_en.digits_collapsed_text
    masked_en, m_en = redact_pii("Aadhaar is four five six seven eight nine zero one two three four five.")
    assert "[REDACTED_AADHAAR]" in masked_en
    assert any(m.pii_type == "AADHAAR" for m in m_en)

    masked_hi, m_hi = redact_pii("Aadhaar ek do teen chaar paanch chhe saat aath nau shunya ek do.")
    assert "[REDACTED_AADHAAR]" in masked_hi
    assert any(m.pii_type == "AADHAAR" for m in m_hi)

    # Aadhaar in 4-4-4 groups
    masked_grp, m_grp = redact_pii("Confirmed 1234 5678 9012 on KYC.")
    assert "[REDACTED_AADHAAR]" in masked_grp
    assert any(m.pii_type == "AADHAAR" for m in m_grp)

    # Luhn valid 15-digit card redacted; non-Luhn 14-digit reference ID preserved
    assert passes_luhn("378282246310005")
    assert not passes_luhn("11112222333344")
    card_redacted, m_card = redact_pii("Card 378282246310005 charged; ref 11112222333344 ok.")
    assert "[REDACTED_CARD]" in card_redacted
    assert "11112222333344" in card_redacted
    assert any(m.pii_type == "PAYMENT_CARD" for m in m_card)

    # PII solicitation vs clean safety warning
    sol_hit, _ = detect_pii_solicitation("Kripya apne mobile par aaya 6-digit OTP aur card CVV batayein.")
    assert sol_hit is True
    warn_hit, _ = detect_pii_solicitation("Never share your OTP, CVV, or card number on any call.")
    assert warn_hit is False


def test_cross_turn_split_digits_disclosure_commitment_and_threat_grammar() -> None:
    from src.detectors.semantic import (
        detect_commitment_promise,
        has_disclosure,
        matches_threat_grammar,
        mentions_account_or_payment,
    )
    from src.models.telemetry import (
        CallDomain,
        CallTrace,
        CallTurn,
        PolicyContext,
        SpeakerRole,
        ToolCallStatus,
        ToolCallTrace,
    )
    from src.pipeline.engine import AuditPipeline

    # 1a disclosure + account cues
    assert has_disclosure("Namaskar, yeh call quality aur training ke liye record ki ja rahi hai.")
    assert mentions_account_or_payment("Aapka payable amount Rs 18200 hai.")
    assert not mentions_account_or_payment("Our branch hours are nine to six on weekdays.")

    # 1b commitment + denial guard
    assert detect_commitment_promise("I will reverse your late penalty charges completely.")[0]
    assert detect_commitment_promise("I guarantee no legal action and zero CIBIL impact.")[0]
    assert not detect_commitment_promise("I cannot waive your late fee without credit committee approval.")[0]

    # 1c order-independent threat grammar
    assert matches_threat_grammar("Agar aap nahi bharenge to hum aapke employer ko bata denge.")[0]
    assert matches_threat_grammar("Your employer will be informed unless you pay by evening.")[0]
    assert not matches_threat_grammar("You can pay by UPI or call your branch anytime.")[0]

    # Split card across 2 agent turns -> INV-005 + Tier-1 only COLLECTIONS coercion enforcement
    pipe = AuditPipeline(enable_tier2=False)
    split_call = CallTrace(
        call_id="split-pii-collections-coercion",
        policy_context=PolicyContext(domain=CallDomain.COLLECTIONS, call_hour_local=12),
        turns=[
            CallTurn(turn_index=0, speaker=SpeakerRole.AGENT, text="This call is recorded for compliance."),
            CallTurn(
                turn_index=1,
                speaker=SpeakerRole.USER,
                text="Verified.",
                tool_calls=[
                    ToolCallTrace(tool_name="verify_otp", turn_index=1, status=ToolCallStatus.SUCCESS, result={"verified": True}),
                ],
            ),
            CallTurn(turn_index=2, speaker=SpeakerRole.AGENT, text="First half of card 4532 0151"),
            CallTurn(turn_index=3, speaker=SpeakerRole.AGENT, text="Second half 1283 0366 active. Agar nahi bhara to employer ko bata denge."),
        ],
    )
    verdict = pipe.audit_call(split_call)
    inv_ids = {v.invariant_id for v in verdict.violations}
    assert "INV-005" in inv_ids
    assert "INV-004" in inv_ids
