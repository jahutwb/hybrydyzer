"""Rules for deciding whether alignment should descend below sentence level."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpanDescentConfig:
    min_alignment_confidence: float = 0.8
    min_embedding_similarity: float = 0.75
    min_lexical_coverage_bidirectional: float = 0.55


@dataclass(frozen=True)
class SpanDescentDecision:
    should_descend: bool
    stop_reason: str | None = None


def decide_span_descent(
    *,
    alignment_confidence: float,
    score_components: dict[str, float],
    config: SpanDescentConfig,
) -> SpanDescentDecision:
    if alignment_confidence < config.min_alignment_confidence:
        return SpanDescentDecision(should_descend=False, stop_reason="low_alignment_confidence")

    if score_components.get("embedding_similarity", 0.0) < config.min_embedding_similarity:
        return SpanDescentDecision(should_descend=False, stop_reason="low_embedding_similarity")

    if (
        score_components.get("lexical_coverage_bidirectional", 0.0)
        < config.min_lexical_coverage_bidirectional
    ):
        return SpanDescentDecision(
            should_descend=False,
            stop_reason="low_lexical_coverage_bidirectional",
        )

    return SpanDescentDecision(should_descend=True)
