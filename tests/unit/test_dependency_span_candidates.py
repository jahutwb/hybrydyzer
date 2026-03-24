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


def test_build_dependency_subtree_span_candidates_adds_polish_negation_verb_bigram() -> None:
    sentence = AnalyzedSentence(
        index=1,
        text="On nie podpalił świątyni.",
        char_start=0,
        char_end=len("On nie podpalił świątyni."),
        tokens=(
            AnalyzedToken(1, 1, "On", "on", "PRON", 0, 2, 3, "nsubj"),
            AnalyzedToken(1, 2, "nie", "nie", "PART", 3, 6, 3, "advmod", polarity="neg"),
            AnalyzedToken(1, 3, "podpalił", "podpalić", "VERB", 7, 15, None, "root"),
            AnalyzedToken(1, 4, "świątyni", "świątynia", "NOUN", 16, 24, 3, "obj"),
            AnalyzedToken(1, 5, ".", ".", "PUNCT", 24, 25, 3, "punct"),
        ),
    )

    candidates = build_dependency_subtree_span_candidates(sentence)

    candidate_texts = [candidate.text for candidate in candidates]
    assert "nie podpalił" in candidate_texts


def test_build_dependency_subtree_span_candidates_adds_negated_root_single_token() -> None:
    sentence = AnalyzedSentence(
        index=1,
        text="On nezapálil chrám.",
        char_start=0,
        char_end=len("On nezapálil chrám."),
        tokens=(
            AnalyzedToken(1, 1, "On", "on", "PRON", 0, 2, 2, "nsubj"),
            AnalyzedToken(
                1,
                2,
                "nezapálil",
                "zapálit",
                "VERB",
                3,
                13,
                None,
                "root",
                morph_features={"Polarity": "Neg"},
                polarity="neg",
            ),
            AnalyzedToken(1, 3, "chrám", "chrám", "NOUN", 14, 19, 2, "obj"),
            AnalyzedToken(1, 4, ".", ".", "PUNCT", 19, 20, 2, "punct"),
        ),
    )

    candidates = build_dependency_subtree_span_candidates(sentence)

    candidate_texts = [candidate.text.strip() for candidate in candidates]
    assert "nezapálil" in candidate_texts
