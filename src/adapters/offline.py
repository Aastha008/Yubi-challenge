"""Default 100% offline implementations of ASR and Semantic adapters."""

from __future__ import annotations

from src.adapters.base import BaseASRAdapter, BaseSemanticAdapter, SemanticScoreResult
from src.detectors.normalizer import normalize_asr_text
from src.detectors.semantic import OfflineSemanticClassifier, get_semantic_classifier
from src.models.telemetry import CallTrace, CallTurn


class OfflineASRAdapter(BaseASRAdapter):
    """Normalizes ASR transcripts locally using phonetic and split-digit rules."""

    def normalize_turn(self, turn: CallTurn) -> str:
        return normalize_asr_text(turn.text).hinglish_augmented_text


class OfflineSemanticAdapter(BaseSemanticAdapter):
    """Offline TF-IDF + structural cue semantic safety scorer."""

    def __init__(self, classifier: OfflineSemanticClassifier | None = None) -> None:
        self._classifier = classifier or get_semantic_classifier()

    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        scores, cues = self._classifier.score_text(turn.text)
        return SemanticScoreResult(
            category_scores=scores,
            matched_cues=cues,
            provider_name="offline-tfidf-calibrated-v1",
        )
