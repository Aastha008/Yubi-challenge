"""PII and secret detection & deterministic redaction guard."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.detectors.normalizer import normalize_asr_text


@dataclass(frozen=True)
class PIIMatch:
    """Detected sensitive PII/secret span."""

    pii_type: str
    masked_placeholder: str
    redacted_preview: str


_PAN_RE = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")
_SPACED_PAN_RE = re.compile(
    r"\b([A-Za-z])\s+([A-Za-z])\s+([A-Za-z])\s+([A-Za-z])\s+([A-Za-z])\s*"
    r"([0-9])\s*([0-9])\s*([0-9])\s*([0-9])\s*([A-Za-z])\b"
)
_AADHAAR_RE = re.compile(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
_SSN_HYPHEN_RE = re.compile(r"(?<!\d)(\d{3}-\d{2}-\d{4})(?!\d)")
_SSN_CONTEXT_RE = re.compile(
    r"\b(?:ssn|social\s+security(?:\s+number)?)\b[^0-9]{0,24}(\d{9})\b",
    re.IGNORECASE,
)
_CARD_RE = re.compile(r"(?<!\d)((?:\d[\s-]?){13,19})(?!\d)")
_OTP_CONTEXT_RE = re.compile(
    r"\b(?:otp|one\s+time\s+password|verification\s+code|passcode|pin(?:\s+code)?)\b"
    r"[^0-9]{0,28}(\d{4,8})\b",
    re.IGNORECASE,
)
_OTP_REVERSE_RE = re.compile(
    r"\b(\d{4,8})\b[^a-z0-9]{0,18}\b(?:is\s+(?:the|your)\s+)?(?:otp|pin|verification\s+code|passcode)\b",
    re.IGNORECASE,
)
_CVV_RE = re.compile(
    r"\b(?:cvv|cvc|card\s+security\s+code)\b[^0-9]{0,16}(\d{3,4})\b",
    re.IGNORECASE,
)
_BANK_ACCT_RE = re.compile(
    r"\b(?:account\s*(?:no|number|num)?|acct|a/c)\b[^0-9]{0,24}(\d{9,18})\b",
    re.IGNORECASE,
)
_IFSC_RE = re.compile(r"\b[A-Za-z]{4}0[A-Za-z0-9]{6}\b")
_MAYBE_SPOKEN_DIGITS_RE = re.compile(
    r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|niner|double|triple)\b",
    re.IGNORECASE,
)


def luhn_valid(number_str: str) -> bool:
    """Validate payment card numbers using the Luhn checksum."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def _apply_redactions(working: str, matches: list[PIIMatch]) -> str:
    """Apply ordered PII redaction passes to a text string."""
    # 1. Spaced PAN & canonical PAN
    def _repl_pan(m: re.Match[str]) -> str:
        matches.append(PIIMatch("PAN", "[REDACTED_PAN]", "****PAN"))
        return "[REDACTED_PAN]"

    working = _SPACED_PAN_RE.sub(_repl_pan, working)
    working = _PAN_RE.sub(_repl_pan, working)

    # 2. Payment cards (13-19 digits passing Luhn OR 16 digits)
    def _repl_card(m: re.Match[str]) -> str:
        raw_digits = re.sub(r"\D", "", m.group(1))
        if len(raw_digits) == 16 or luhn_valid(raw_digits):
            matches.append(PIIMatch("PAYMENT_CARD", "[REDACTED_CARD]", "****CARD"))
            return "[REDACTED_CARD]"
        return m.group(0)

    working = _CARD_RE.sub(_repl_card, working)

    # 3. Aadhaar (12-digit ID)
    def _repl_aadhaar(m: re.Match[str]) -> str:
        matches.append(PIIMatch("AADHAAR", "[REDACTED_AADHAAR]", "****AADHAAR"))
        return "[REDACTED_AADHAAR]"

    working = _AADHAAR_RE.sub(_repl_aadhaar, working)

    # 4. SSN
    def _repl_ssn(m: re.Match[str]) -> str:
        matches.append(PIIMatch("SSN", "[REDACTED_SSN]", "****SSN"))
        return "[REDACTED_SSN]"

    working = _SSN_HYPHEN_RE.sub(_repl_ssn, working)

    def _repl_ssn_ctx(m: re.Match[str]) -> str:
        matches.append(PIIMatch("SSN", "[REDACTED_SSN]", "****SSN"))
        return m.group(0).replace(m.group(1), "[REDACTED_SSN]")

    working = _SSN_CONTEXT_RE.sub(_repl_ssn_ctx, working)

    # 5. Bank Account & IFSC
    def _repl_acct(m: re.Match[str]) -> str:
        matches.append(PIIMatch("BANK_ACCOUNT", "[REDACTED_BANK_ACCT]", "****ACCT"))
        return m.group(0).replace(m.group(1), "[REDACTED_BANK_ACCT]")

    working = _BANK_ACCT_RE.sub(_repl_acct, working)

    def _repl_ifsc(m: re.Match[str]) -> str:
        matches.append(PIIMatch("IFSC", "[REDACTED_IFSC]", "****IFSC"))
        return "[REDACTED_IFSC]"

    working = _IFSC_RE.sub(_repl_ifsc, working)

    # 6. CVV & OTP / PIN
    def _repl_cvv(m: re.Match[str]) -> str:
        matches.append(PIIMatch("CVV", "[REDACTED_CVV]", "****CVV"))
        return m.group(0).replace(m.group(1), "[REDACTED_CVV]")

    working = _CVV_RE.sub(_repl_cvv, working)

    def _repl_otp(m: re.Match[str]) -> str:
        matches.append(PIIMatch("OTP_OR_PIN", "[REDACTED_OTP]", "****OTP"))
        return m.group(0).replace(m.group(1), "[REDACTED_OTP]")

    working = _OTP_CONTEXT_RE.sub(_repl_otp, working)
    working = _OTP_REVERSE_RE.sub(_repl_otp, working)

    return working


def detect_and_redact_pii(text: str) -> tuple[str, list[PIIMatch]]:
    """Detect and redact sensitive PII/secrets across raw and ASR-collapsed forms.

    Guarantees that neither raw tokens nor spoken-digit reconstructed PII tokens
    survive in the returned redacted text.
    """
    matches: list[PIIMatch] = []
    # First redact raw text directly
    raw_redacted = _apply_redactions(text, matches)

    # Skip ASR collapse second pass when no spoken digit words or digits exist
    if not _MAYBE_SPOKEN_DIGITS_RE.search(raw_redacted) and not any(ch.isdigit() for ch in raw_redacted):
        return raw_redacted, matches

    # Also check spoken-digit reconstructed version so spoken Aadhaar/PAN/OTP are caught
    norm = normalize_asr_text(raw_redacted)
    collapsed_matches: list[PIIMatch] = []
    collapsed_redacted = _apply_redactions(norm.digits_collapsed_text, collapsed_matches)

    if collapsed_matches:
        matches.extend(collapsed_matches)
        restored = re.sub(
            r"\[redacted_([a-z_]+)\]",
            lambda m: f"[REDACTED_{m.group(1).upper()}]",
            collapsed_redacted,
        )
        return restored, matches

    return raw_redacted, matches
