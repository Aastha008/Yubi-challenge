"""Interfaces for pluggable ASR and safety scoring adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.models.telemetry import CallTrace, CallTurn


@dataclass(frozen=True)
class SemanticScoreResult:
    """Category scores and cues returned for a turn."""

    category_scores: dict[str, float] = field(default_factory=dict)
    matched_cues: list[str] = field(default_factory=list)
    provider_name: str = "offline-tfidf-calibrated"


class BaseASRAdapter(ABC):
    """Interface for cleaning up or rescoring ASR transcripts."""

    @abstractmethod
    def normalize_turn(self, turn: CallTurn) -> str:
        """Return cleaned transcript text for a turn."""


class BaseSemanticAdapter(ABC):
    """Interface for scoring safety and policy risks on a turn."""

    @abstractmethod
    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        """Return violation probability scores for a single turn."""
