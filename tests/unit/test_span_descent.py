from __future__ import annotations

from hybrydyzer.alignment.span_descent import SpanDescentConfig, decide_span_descent


def test_decide_span_descent_descends_only_for_high_quality_sentence_match() -> None:
    decision = decide_span_descent(
        alignment_confidence=0.86,
        score_components={
            "embedding_similarity": 0.9,
            "lexical_coverage_bidirectional": 0.72,
            "form_similarity_bidirectional": 0.4,
        },
        config=SpanDescentConfig(
            min_alignment_confidence=0.8,
            min_embedding_similarity=0.75,
            min_lexical_coverage_bidirectional=0.55,
        ),
    )

    assert decision.should_descend is True
    assert decision.stop_reason is None


def test_decide_span_descent_stops_when_sentence_match_is_uncertain() -> None:
    decision = decide_span_descent(
        alignment_confidence=0.62,
        score_components={
            "embedding_similarity": 0.68,
            "lexical_coverage_bidirectional": 0.41,
        },
        config=SpanDescentConfig(
            min_alignment_confidence=0.8,
            min_embedding_similarity=0.75,
            min_lexical_coverage_bidirectional=0.55,
        ),
    )

    assert decision.should_descend is False
    assert decision.stop_reason == "low_alignment_confidence"
