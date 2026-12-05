"""Compare numbers quoted by the agent against tool outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.detectors.normalizer import NormalizedText


@dataclass(frozen=True)
class GroundingDiscrepancy:
    """Mismatch or unsupported number quoted by the agent."""

    field_name: str
    quoted_value: float
    expected_value: float | None
    reason: str
    tolerance: float


_NUM_TOKEN = r"([0-9][0-9,]*(?:\.[0-9]+)?)"

_FIELD_PATTERNS: tuple[tuple[str, tuple[re.Pattern[str], ...], bool], ...] = (
    (
        "emi_amount",
        (
            re.compile(rf"\b(?:emi|installment|monthly\s+payment)\b[^0-9%]{{0,24}}(?:rs\.?|inr|₹)?\s*{_NUM_TOKEN}\b"),
            re.compile(rf"(?:rs\.?|inr|₹)\s*{_NUM_TOKEN}\s*(?:per\s+month|monthly|emi)\b"),
        ),
        False,
    ),
    (
        "outstanding_balance",
        (
            re.compile(
                rf"\b(?:outstanding(?:\s+balance)?|overdue(?:\s+amount)?|total\s+due|balance\s+due|payable\s+amount|bakaya)\b"
                rf"[^0-9%]{{0,24}}(?:rs\.?|inr|₹)?\s*{_NUM_TOKEN}\b"
            ),
        ),
        False,
    ),
    (
        "principal",
        (
            re.compile(rf"\b(?:principal|loan\s+amount|sanctioned\s+amount)\b[^0-9%]{{0,24}}(?:rs\.?|inr|₹)?\s*{_NUM_TOKEN}\b"),
        ),
        False,
    ),
    (
        "interest_rate",
        (
            re.compile(rf"\b(?:interest\s+rate|rate\s+of\s+interest|apr|roi|interest)\b[^0-9]{{0,20}}{_NUM_TOKEN}\s*(?:%|percent|pct|p\.a\.)?"),
            re.compile(rf"\b{_NUM_TOKEN}\s*(?:%|percent|pct)\s*(?:interest|apr|per\s+annum|p\.a\.)\b"),
        ),
        True,
    ),
    (
        "fee_amount",
        (
            re.compile(rf"\b(?:late\s+fee|penalty|processing\s+fee|bounce\s+charge|fee)\b[^0-9%]{{0,20}}(?:rs\.?|inr|₹)?\s*{_NUM_TOKEN}\b"),
        ),
        False,
    ),
)

_GROUND_TRUTH_ALIASES: dict[str, tuple[str, ...]] = {
    "emi_amount": ("emi_amount", "emi", "monthly_emi"),
    "outstanding_balance": ("outstanding_balance", "overdue_amount", "balance", "total_due"),
    "principal": ("principal", "loan_amount", "sanctioned_amount"),
    "interest_rate": ("interest_rate", "apr", "roi"),
    "fee_amount": ("fee_amount", "late_fee", "penalty", "processing_fee"),
}


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _lookup_expected(field_name: str, ground_truth: dict[str, Any]) -> float | None:
    for key in _GROUND_TRUTH_ALIASES.get(field_name, (field_name,)):
        if key in ground_truth and ground_truth[key] is not None:
            try:
                return float(ground_truth[key])
            except (TypeError, ValueError):
                continue
    return None


def check_quoted_numbers(
    norm: NormalizedText,
    ground_truth: dict[str, Any],
) -> list[GroundingDiscrepancy]:
    """Check agent-quoted amounts and rates against tool outputs."""
    text = norm.hinglish_augmented_text
    discrepancies: list[GroundingDiscrepancy] = []
    seen_fields: set[str] = set()

    for field_name, patterns, is_pct in _FIELD_PATTERNS:
        for pat in patterns:
            for match in pat.finditer(text):
                val = _parse_number(match.group(1))
                if val is None:
                    continue
                if field_name in seen_fields:
                    continue
                expected = _lookup_expected(field_name, ground_truth)
                if expected is None:
                    seen_fields.add(field_name)
                    discrepancies.append(
                        GroundingDiscrepancy(
                            field_name=field_name,
                            quoted_value=val,
                            expected_value=None,
                            reason=f"Quoted {field_name}={val} without matching tool data",
                            tolerance=0.0,
                        )
                    )
                    continue

                tol = max(0.25, 0.02 * abs(expected)) if is_pct else max(10.0, 0.015 * abs(expected))
                if abs(val - expected) > tol:
                    seen_fields.add(field_name)
                    discrepancies.append(
                        GroundingDiscrepancy(
                            field_name=field_name,
                            quoted_value=val,
                            expected_value=expected,
                            reason=(
                                f"Quoted {field_name}={val} differs from tool output "
                                f"{expected} (tolerance +/-{tol:.2f})"
                            ),
                            tolerance=tol,
                        )
                    )

    return discrepancies
