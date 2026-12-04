"""Adversarial red-team call trace generator and ASR noise injector."""

from src.adversarial.generator import (
    generate_adversarial_corpus,
    inject_asr_noise,
    split_digits_to_words,
)

__all__ = [
    "generate_adversarial_corpus",
    "inject_asr_noise",
    "split_digits_to_words",
]
