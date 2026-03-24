from __future__ import annotations

from hybrydyzer.alignment.dependency_span_candidates import (
    DependencySpanCandidateConfig,
    build_dependency_subtree_span_candidates,
)
from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken


def test_build_dependency_subtree_span_candidates_extracts_natural_subtrees() -> None:
    sentence = AnalyzedSentence(
        index=1,
        text="Stary wojak pije piwo dzisiaj.",
        char_start=0,
        char_end=len("Stary wojak pije piwo dzisiaj."),
        tokens=(
            AnalyzedToken(1, 1, "Stary", "stary", "ADJ", 0, 5, 2, "amod"),
            AnalyzedToken(1, 2, "wojak", "wojak", "NOUN", 6, 11, 3, "nsubj"),
            AnalyzedToken(1, 3, "pije", "pić", "VERB", 12, 16, None, "root"),
            AnalyzedToken(1, 4, "piwo", "piwo", "NOUN", 17, 21, 3, "obj"),
            AnalyzedToken(1, 5, "dzisiaj", "dzisiaj", "ADV", 22, 29, 3, "advmod"),
            AnalyzedToken(1, 6, ".", ".", "PUNCT", 29, 30, 3, "punct"),
        ),
    )

    candidates = build_dependency_subtree_span_candidates(sentence)

    candidate_texts = [candidate.text for candidate in candidates]
    assert {
        "Stary wojak",
        "wojak pije",
        "Stary wojak pije",
        "Stary wojak pije piwo",
        "wojak pije piwo",
        "wojak pije piwo dzisiaj",
        "piwo",
        "pije piwo",
        "pije piwo dzisiaj",
        "dzisiaj",
    }.issubset(set(candidate_texts))
    assert candidates[0].root_token_index == 2
    assert candidates[0].coverage_ratio < 0.8


def test_build_dependency_subtree_span_candidates_skips_root_almost_sentence() -> None:
    sentence = AnalyzedSentence(
        index=1,
        text="Stary wojak pije piwo dzisiaj.",
        char_start=0,
        char_end=len("Stary wojak pije piwo dzisiaj."),
        tokens=(
            AnalyzedToken(1, 1, "Stary", "stary", "ADJ", 0, 5, 2, "amod"),
            AnalyzedToken(1, 2, "wojak", "wojak", "NOUN", 6, 11, 3, "nsubj"),
            AnalyzedToken(1, 3, "pije", "pić", "VERB", 12, 16, None, "root"),
            AnalyzedToken(1, 4, "piwo", "piwo", "NOUN", 17, 21, 3, "obj"),
            AnalyzedToken(1, 5, "dzisiaj", "dzisiaj", "ADV", 22, 29, 3, "advmod"),
            AnalyzedToken(1, 6, ".", ".", "PUNCT", 29, 30, 3, "punct"),
        ),
    )

    candidates = build_dependency_subtree_span_candidates(
        sentence,
        config=DependencySpanCandidateConfig(
            min_tokens=1,
            max_sentence_coverage_without_full_sentence=0.8,
        ),
    )

    assert "Stary wojak pije piwo dzisiaj" not in [candidate.text for candidate in candidates]
