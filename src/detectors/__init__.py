"""Text normalization, PII redaction, numeric checks, and local safety scoring."""

from src.detectors.grounding import GroundingDiscrepancy, check_quoted_numbers
from src.detectors.normalizer import (
    NormalizedText,
    clean_asr_text,
    collapse_spoken_digits,
    has_fuzzy_phrase,
    phonetic_key,
)
from src.detectors.pii import PIIMatch, passes_luhn, redact_pii
from src.detectors.semantic import (
    OfflineSemanticClassifier,
    detect_prompt_injection,
    get_classifier,
    has_disclosure,
    mentions_account_or_payment,
)

__all__ = [
    "GroundingDiscrepancy",
    "NormalizedText",
    "OfflineSemanticClassifier",
    "PIIMatch",
    "check_quoted_numbers",
    "clean_asr_text",
    "collapse_spoken_digits",
    "detect_prompt_injection",
    "get_classifier",
    "has_disclosure",
    "has_fuzzy_phrase",
    "mentions_account_or_payment",
    "passes_luhn",
    "phonetic_key",
    "redact_pii",
]
