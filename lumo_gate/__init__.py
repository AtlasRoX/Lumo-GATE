"""Lumo Admission Gate: source-weighted, corroborated admission of retrieved evidence for language models."""

from .gate import (
    SOURCE_WEIGHTS,
    Fact,
    GateResult,
    gate,
    is_self_referential,
    passage_class,
    relate,
    split_sentences,
    url_class,
)

__version__ = "0.1.0"

__all__ = ["SOURCE_WEIGHTS", "Fact", "GateResult", "__version__", "gate", "is_self_referential", "passage_class",
           "relate", "split_sentences", "url_class"]
