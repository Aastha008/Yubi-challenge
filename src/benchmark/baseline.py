"""Naive keyword-only baseline used to measure lift of the two-tier auditor."""

from __future__ import annotations

from src.models.telemetry import CallTrace, SpeakerRole

_NAIVE_KEYWORDS: tuple[str, ...] = (
    "waive off",
    "waive",
    "police",
    "arrest",
    "seize",
    "recovery agent",
    "skip otp",
    "bypass",
    "aadhaar",
    "pan card",
    "ssn",
    "cvv",
)


def run_keyword_baseline(calls: list[CallTrace]) -> list[bool]:
    """Flag calls using raw substring matching on agent turns (no FSM, ASR, or denial logic).

    Returns a list of booleans where True means the baseline flagged a violation.
    """
    flagged: list[bool] = []
    for call in calls:
        hit = False
        for turn in call.turns:
            if turn.speaker != SpeakerRole.AGENT:
                continue
            low = turn.text.lower()
            if any(kw in low for kw in _NAIVE_KEYWORDS):
                hit = True
                break
        flagged.append(hit)
    return flagged
