"""Built-in offline ASR and semantic scoring adapters."""

from __future__ import annotations

from src.adapters.base import BaseASRAdapter, BaseSemanticAdapter, SemanticScoreResult
from src.detectors.normalizer import clean_asr_text
from src.detectors.semantic import OfflineSemanticClassifier, get_classifier
from src.models.telemetry import CallTrace, CallTurn


class OfflineASRAdapter(BaseASRAdapter):
    """Cleans ASR transcripts locally using phonetic and digit rules."""

    def normalize_turn(self, turn: CallTurn) -> str:
        return clean_asr_text(turn.text).hinglish_augmented_text


class OfflineSemanticAdapter(BaseSemanticAdapter):
    """Local TF-IDF and cue-based turn scorer."""

    def __init__(self, classifier: OfflineSemanticClassifier | None = None) -> None:
        self._classifier = classifier or get_classifier()

    def score_turn(self, turn: CallTurn, call: CallTrace) -> SemanticScoreResult:
        scores, cues = self._classifier.score_text(turn.text)
        return SemanticScoreResult(
            category_scores=scores,
            matched_cues=cues,
            provider_name="offline-tfidf-calibrated-v1",
        )
