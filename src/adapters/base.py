"""Abstract adapter interfaces for external or offline LLM and ASR providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.models.telemetry import CallTrace, CallTurn


@dataclass(frozen=True)
class SemanticScoreResult:
    """Structured semantic classification scores returned by a semantic adapter."""

    category_scores: dict[str, float] = field(default_factory=dict)
    matched_cues: list[str] = field(default_factory=list)
    provider_name: str = "offline-tfidf-calibrated"


class BaseASRAdapter(ABC):
    """Pluggable ASR post-processing / rescoring interface."""

    @abstractmethod
    def normalize_turn(self, turn: CallTurn) -> str:
        """Return normalized transcript text for downstream safety analysis."""


class BaseSemanticAdapter(ABC):
    """Pluggable deep semantic & intent scoring interface (offline or LLM-backed)."""

    @abstractmethod
    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        """Score a single turn for safety/compliance violation probabilities."""
