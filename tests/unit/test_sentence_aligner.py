from __future__ import annotations

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig
from hybrydyzer.alignment.sentence_aligner import (
    SentenceAlignerConfig,
    SpanAlignerConfig,
    align_paragraph_sentences,
)
from hybrydyzer.alignment.span_descent import SpanDescentConfig
from hybrydyzer.alignment.token_aligner import TokenAlignerConfig
from hybrydyzer.dictionary.matcher import DictionaryMatcher
from hybrydyzer.models.dictionary import BilingualLemmaDictionary, LemmaTranslationEntry
from hybrydyzer.models.ingest import Paragraph, Sentence
from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken, TextAnalysis


class FakeEmbeddingBackend(EmbeddingBackend):
    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        self._scores = scores

    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        return self._scores.get((source_text, target_text), 0.05)

    def prepare_texts(self, texts: list[str]) -> None:
        return None


class FakeAnalysisBackend:
    def __init__(self, analyses: dict[tuple[str, str], TextAnalysis]) -> None:
        self._analyses = analyses

    def analyze(self, lang: str, text: str) -> TextAnalysis:
        return self._analyses[(lang, text)]


def _paragraph(paragraph_id: str, text: str, sentence_texts: list[str]) -> Paragraph:
    cursor = 0
    sentences: list[Sentence] = []
    for index, sentence_text in enumerate(sentence_texts, start=1):
        char_start = text.index(sentence_text, cursor)
        char_end = char_start + len(sentence_text)
        cursor = char_end
        sentences.append(
            Sentence(
                id=f"{paragraph_id}-s-{index:04d}",
                index=index,
                text=sentence_text,
                char_start=char_start,
                char_end=char_end,
            )
        )
    return Paragraph(
        id=paragraph_id,
        index=1,
        text=text,
        char_start=0,
        char_end=len(text),
        sentences=sentences,
        source_fragments=[],
        kind="paragraph",
    )


def test_align_paragraph_sentences_builds_full_coverage_one_to_one_alignment() -> None:
    source = _paragraph("source-p-1", "Ala ma kota. Kot ma Ale?", ["Ala ma kota.", "Kot ma Ale?"])
    target = _paragraph(
        "target-p-1",
        "Alena ma kocku. Kocour zna Alenu?",
        ["Alena ma kocku.", "Kocour zna Alenu?"],
    )
    backend = FakeEmbeddingBackend(
        {
            ("Ala ma kota.", "Alena ma kocku."): 0.94,
            ("Kot ma Ale?", "Kocour zna Alenu?"): 0.91,
            ("Ala ma kota.", "Kocour zna Alenu?"): 0.10,
            ("Kot ma Ale?", "Alena ma kocku."): 0.15,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        source_lang="pl",
        target_lang="cs",
    )

    assert artifact.alignment_level == "sentence"
    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["source-p-1-s-0001"]
    assert artifact.candidates[0].target_unit_ids == ["target-p-1-s-0001"]
    assert artifact.candidates[0].target_surface_text.endswith(".")
    assert artifact.candidates[1].source_unit_ids == ["source-p-1-s-0002"]
    assert artifact.candidates[1].target_unit_ids == ["target-p-1-s-0002"]


def test_align_paragraph_sentences_supports_one_to_two_grouping() -> None:
    source = _paragraph("source-p-2", "Dlugie pierwsze. Drugie.", ["Dlugie pierwsze.", "Drugie."])
    target = _paragraph("target-p-2", "Prvni cast. Druha cast. Zaver.", ["Prvni cast.", "Druha cast.", "Zaver."])
    backend = FakeEmbeddingBackend(
        {
            ("Dlugie pierwsze.", "Prvni cast."): 0.30,
            ("Dlugie pierwsze.", "Druha cast."): 0.20,
            ("Dlugie pierwsze.", "Zaver."): 0.05,
            ("Dlugie pierwsze.", "Prvni cast. Druha cast."): 0.95,
            ("Dlugie pierwsze.", "Druha cast. Zaver."): 0.15,
            ("Drugie.", "Zaver."): 0.93,
            ("Drugie.", "Druha cast."): 0.12,
            ("Drugie.", "Prvni cast. Druha cast."): 0.11,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        source_lang="pl",
        target_lang="cs",
    )

    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["source-p-2-s-0001"]
    assert artifact.candidates[0].target_unit_ids == ["target-p-2-s-0001", "target-p-2-s-0002"]
    assert artifact.candidates[1].source_unit_ids == ["source-p-2-s-0002"]
    assert artifact.candidates[1].target_unit_ids == ["target-p-2-s-0003"]


def test_align_paragraph_sentences_supports_two_to_one_grouping() -> None:
    source = _paragraph("source-p-3", "Prvni cast. Druha cast. Zaver.", ["Prvni cast.", "Druha cast.", "Zaver."])
    target = _paragraph("target-p-3", "Dlugie pierwsze. Drugie.", ["Dlugie pierwsze.", "Drugie."])
    backend = FakeEmbeddingBackend(
        {
            ("Prvni cast.", "Dlugie pierwsze."): 0.28,
            ("Druha cast.", "Dlugie pierwsze."): 0.22,
            ("Prvni cast. Druha cast.", "Dlugie pierwsze."): 0.96,
            ("Zaver.", "Drugie."): 0.92,
            ("Druha cast. Zaver.", "Drugie."): 0.14,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        source_lang="cs",
        target_lang="pl",
    )

    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["source-p-3-s-0001", "source-p-3-s-0002"]
    assert artifact.candidates[0].target_unit_ids == ["target-p-3-s-0001"]
    assert artifact.candidates[1].source_unit_ids == ["source-p-3-s-0003"]
    assert artifact.candidates[1].target_unit_ids == ["target-p-3-s-0002"]


def test_align_paragraph_sentences_supports_two_to_two_grouping() -> None:
    source = _paragraph("source-p-4", "Pierwsze A. Pierwsze B. Drugie.", ["Pierwsze A.", "Pierwsze B.", "Drugie."])
    target = _paragraph("target-p-4", "Prvni A. Prvni B. Zaver.", ["Prvni A.", "Prvni B.", "Zaver."])
    backend = FakeEmbeddingBackend(
        {
            ("Pierwsze A.", "Prvni A."): 0.32,
            ("Pierwsze B.", "Prvni B."): 0.31,
            ("Pierwsze A. Pierwsze B.", "Prvni A. Prvni B."): 0.98,
            ("Drugie.", "Zaver."): 0.91,
            ("Pierwsze B. Drugie.", "Prvni B. Zaver."): 0.20,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            grouping_penalty=0.02,
        ),
        source_lang="pl",
        target_lang="cs",
    )

    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["source-p-4-s-0001", "source-p-4-s-0002"]
    assert artifact.candidates[0].target_unit_ids == ["target-p-4-s-0001", "target-p-4-s-0002"]
    assert artifact.candidates[1].source_unit_ids == ["source-p-4-s-0003"]
    assert artifact.candidates[1].target_unit_ids == ["target-p-4-s-0003"]


def test_align_paragraph_sentences_attaches_span_alignment_for_high_confidence_atomic_sentence_match() -> None:
    source = _paragraph("source-p-5", "Stary wojak pije piwo.", ["Stary wojak pije piwo."])
    target = _paragraph("target-p-5", "Starý voják pije pivo.", ["Starý voják pije pivo."])
    backend = FakeEmbeddingBackend(
        {
            ("Stary wojak pije piwo.", "Starý voják pije pivo."): 0.95,
            ("Stary wojak", "Starý voják"): 0.93,
            ("piwo", "pivo"): 0.92,
        }
    )
    analysis_backend = FakeAnalysisBackend(
        {
            ("pl", "Stary wojak pije piwo."): TextAnalysis(
                lang="pl",
                text="Stary wojak pije piwo.",
                sentences=(
                    AnalyzedSentence(
                        index=1,
                        text="Stary wojak pije piwo.",
                        char_start=0,
                        char_end=len("Stary wojak pije piwo."),
                        tokens=(
                            AnalyzedToken(1, 1, "Stary", "stary", "ADJ", 0, 5, 2, "amod"),
                            AnalyzedToken(1, 2, "wojak", "wojak", "NOUN", 6, 11, 3, "nsubj"),
                            AnalyzedToken(1, 3, "pije", "pić", "VERB", 12, 16, None, "root"),
                            AnalyzedToken(1, 4, "piwo", "piwo", "NOUN", 17, 21, 3, "obj"),
                            AnalyzedToken(1, 5, ".", ".", "PUNCT", 21, 22, 3, "punct"),
                        ),
                    ),
                ),
                tokens=(),
            ),
            ("cs", "Starý voják pije pivo."): TextAnalysis(
                lang="cs",
                text="Starý voják pije pivo.",
                sentences=(
                    AnalyzedSentence(
                        index=1,
                        text="Starý voják pije pivo.",
                        char_start=0,
                        char_end=len("Starý voják pije pivo."),
                        tokens=(
                            AnalyzedToken(1, 1, "Starý", "starý", "ADJ", 0, 5, 2, "amod"),
                            AnalyzedToken(1, 2, "voják", "voják", "NOUN", 6, 11, 3, "nsubj"),
                            AnalyzedToken(1, 3, "pije", "pít", "VERB", 12, 16, None, "root"),
                            AnalyzedToken(1, 4, "pivo", "pivo", "NOUN", 17, 21, 3, "obj"),
                            AnalyzedToken(1, 5, ".", ".", "PUNCT", 21, 22, 3, "punct"),
                        ),
                    ),
                ),
                tokens=(),
            ),
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            span_config=SpanAlignerConfig(
                analysis_backend=analysis_backend,
                descent_config=SpanDescentConfig(
                    min_alignment_confidence=0.7,
                    min_embedding_similarity=0.7,
                    min_lexical_coverage_bidirectional=0.0,
                ),
            ),
        ),
        source_lang="pl",
        target_lang="cs",
    )

    sentence_candidate = artifact.candidates[0]
    assert sentence_candidate.child_alignment_artifact is not None
    assert sentence_candidate.child_alignment_artifact.alignment_level == "span"
    assert sentence_candidate.recursion_stop_reason is None
    target_surface_texts = [
        candidate.target_surface_text for candidate in sentence_candidate.child_alignment_artifact.candidates
    ]
    assert {"Starý voják", "pivo", "voják pije", "pije pivo"}.issubset(target_surface_texts)
    assert len(target_surface_texts) == len(set(target_surface_texts))


def test_align_paragraph_sentences_marks_stop_reason_when_sentence_match_should_not_descend() -> None:
    source = _paragraph("source-p-6", "Ala ma kota.", ["Ala ma kota."])
    target = _paragraph("target-p-6", "Alena ma kocku.", ["Alena ma kocku."])
    backend = FakeEmbeddingBackend(
        {
            ("Ala ma kota.", "Alena ma kocku."): 0.62,
        }
    )
    analysis_backend = FakeAnalysisBackend({})

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            span_config=SpanAlignerConfig(
                analysis_backend=analysis_backend,
                descent_config=SpanDescentConfig(
                    min_alignment_confidence=0.8,
                    min_embedding_similarity=0.75,
                    min_lexical_coverage_bidirectional=0.55,
                ),
            ),
        ),
        source_lang="pl",
        target_lang="cs",
    )

    sentence_candidate = artifact.candidates[0]
    assert sentence_candidate.child_alignment_artifact is None
    assert sentence_candidate.recursion_stop_reason == "low_alignment_confidence"


def test_align_paragraph_sentences_attaches_span_alignment_for_non_atomic_sentence_group() -> None:
    source = _paragraph("source-p-6b", "Dlugie pierwsze zdanie.", ["Dlugie pierwsze zdanie."])
    target = _paragraph(
        "target-p-6b",
        "Prvni kratka cast. Druha cast.",
        ["Prvni kratka cast.", "Druha cast."],
    )
    backend = FakeEmbeddingBackend(
        {
            ("Dlugie pierwsze zdanie.", "Prvni kratka cast. Druha cast."): 0.95,
            ("pierwsze zdanie", "kratka cast"): 0.91,
            ("zdanie", "cast"): 0.82,
        }
    )
    analysis_backend = FakeAnalysisBackend(
        {
            ("pl", "Dlugie pierwsze zdanie."): TextAnalysis(
                lang="pl",
                text="Dlugie pierwsze zdanie.",
                sentences=(
                    AnalyzedSentence(
                        index=1,
                        text="Dlugie pierwsze zdanie.",
                        char_start=0,
                        char_end=len("Dlugie pierwsze zdanie."),
                        tokens=(
                            AnalyzedToken(1, 1, "Dlugie", "długi", "ADJ", 0, 6, 2, "amod"),
                            AnalyzedToken(1, 2, "pierwsze", "pierwszy", "ADJ", 7, 15, 3, "amod"),
                            AnalyzedToken(1, 3, "zdanie", "zdanie", "NOUN", 16, 22, None, "root"),
                            AnalyzedToken(1, 4, ".", ".", "PUNCT", 22, 23, 3, "punct"),
                        ),
                    ),
                ),
                tokens=(),
            ),
            ("cs", "Prvni kratka cast. Druha cast."): TextAnalysis(
                lang="cs",
                text="Prvni kratka cast. Druha cast.",
                sentences=(
                    AnalyzedSentence(
                        index=1,
                        text="Prvni kratka cast.",
                        char_start=0,
                        char_end=18,
                        tokens=(
                            AnalyzedToken(1, 1, "Prvni", "první", "ADJ", 0, 5, 3, "amod"),
                            AnalyzedToken(1, 2, "kratka", "krátký", "ADJ", 6, 12, 3, "amod"),
                            AnalyzedToken(1, 3, "cast", "část", "NOUN", 13, 17, None, "root"),
                            AnalyzedToken(1, 4, ".", ".", "PUNCT", 17, 18, 3, "punct"),
                        ),
                    ),
                    AnalyzedSentence(
                        index=2,
                        text="Druha cast.",
                        char_start=19,
                        char_end=30,
                        tokens=(
                            AnalyzedToken(2, 1, "Druha", "druhý", "ADJ", 19, 24, 2, "amod"),
                            AnalyzedToken(2, 2, "cast", "část", "NOUN", 25, 29, None, "root"),
                            AnalyzedToken(2, 3, ".", ".", "PUNCT", 29, 30, 2, "punct"),
                        ),
                    ),
                ),
                tokens=(),
            ),
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            grouping_penalty=0.0,
            supported_moves=((1, 2),),
            span_config=SpanAlignerConfig(
                analysis_backend=analysis_backend,
                descent_config=SpanDescentConfig(
                    min_alignment_confidence=0.7,
                    min_embedding_similarity=0.7,
                    min_lexical_coverage_bidirectional=0.0,
                ),
                token_config=TokenAlignerConfig(min_token_alignment_confidence=0.0),
                token_descent_min_alignment_confidence=0.0,
                token_descent_max_candidates=10,
            ),
        ),
        source_lang="pl",
        target_lang="cs",
    )

    sentence_candidate = artifact.candidates[0]
    assert sentence_candidate.source_unit_ids == ["source-p-6b-s-0001"]
    assert sentence_candidate.target_unit_ids == ["target-p-6b-s-0001", "target-p-6b-s-0002"]
    assert sentence_candidate.recursion_stop_reason is None
    assert sentence_candidate.child_alignment_artifact is not None
    assert sentence_candidate.child_alignment_artifact.alignment_level == "span"
    target_surface_texts = [
        candidate.target_surface_text.strip()
        for candidate in sentence_candidate.child_alignment_artifact.candidates
    ]
    assert "kratka cast" in target_surface_texts


def test_align_paragraph_sentences_descends_to_token_only_for_best_non_overlapping_spans() -> None:
    source = _paragraph("source-p-7", "Stary wojak pije piwo.", ["Stary wojak pije piwo."])
    target = _paragraph("target-p-7", "Starý voják pije pivo.", ["Starý voják pije pivo."])
    backend = FakeEmbeddingBackend(
        {
            ("Stary wojak pije piwo.", "Starý voják pije pivo."): 0.95,
            ("Stary wojak", "Starý voják"): 0.93,
            ("wojak pije", "voják pije"): 0.90,
            ("pije piwo", "pije pivo"): 0.94,
            ("piwo", "pivo"): 0.92,
            ("Stary", "Starý"): 0.91,
            ("wojak", "voják"): 0.83,
            ("pije", "pije"): 1.0,
            ("piwo", "pivo"): 0.92,
        }
    )
    analysis_backend = FakeAnalysisBackend(
        {
            ("pl", "Stary wojak pije piwo."): TextAnalysis(
                lang="pl",
                text="Stary wojak pije piwo.",
                sentences=(
                    AnalyzedSentence(
                        index=1,
                        text="Stary wojak pije piwo.",
                        char_start=0,
                        char_end=len("Stary wojak pije piwo."),
                        tokens=(
                            AnalyzedToken(1, 1, "Stary", "stary", "ADJ", 0, 5, 2, "amod"),
                            AnalyzedToken(1, 2, "wojak", "wojak", "NOUN", 6, 11, 3, "nsubj"),
                            AnalyzedToken(1, 3, "pije", "pić", "VERB", 12, 16, None, "root"),
                            AnalyzedToken(1, 4, "piwo", "piwo", "NOUN", 17, 21, 3, "obj"),
                            AnalyzedToken(1, 5, ".", ".", "PUNCT", 21, 22, 3, "punct"),
                        ),
                    ),
                ),
                tokens=(),
            ),
            ("cs", "Starý voják pije pivo."): TextAnalysis(
                lang="cs",
                text="Starý voják pije pivo.",
                sentences=(
                    AnalyzedSentence(
                        index=1,
                        text="Starý voják pije pivo.",
                        char_start=0,
                        char_end=len("Starý voják pije pivo."),
                        tokens=(
                            AnalyzedToken(1, 1, "Starý", "starý", "ADJ", 0, 5, 2, "amod"),
                            AnalyzedToken(1, 2, "voják", "voják", "NOUN", 6, 11, 3, "nsubj"),
                            AnalyzedToken(1, 3, "pije", "pít", "VERB", 12, 16, None, "root"),
                            AnalyzedToken(1, 4, "pivo", "pivo", "NOUN", 17, 21, 3, "obj"),
                            AnalyzedToken(1, 5, ".", ".", "PUNCT", 21, 22, 3, "punct"),
                        ),
                    ),
                ),
                tokens=(),
            ),
        }
    )
    dictionary = BilingualLemmaDictionary(
        dictionary_id="pl-cs-test",
        source_lang="pl",
        target_lang="cs",
        entries={
            "stary": LemmaTranslationEntry(source_lemma="stary", target_lemmas=["starý"]),
            "wojak": LemmaTranslationEntry(source_lemma="wojak", target_lemmas=["voják"]),
            "pić": LemmaTranslationEntry(source_lemma="pić", target_lemmas=["pít"]),
            "piwo": LemmaTranslationEntry(source_lemma="piwo", target_lemmas=["pivo"]),
        },
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            span_config=SpanAlignerConfig(
                analysis_backend=analysis_backend,
                descent_config=SpanDescentConfig(
                    min_alignment_confidence=0.7,
                    min_embedding_similarity=0.7,
                    min_lexical_coverage_bidirectional=0.0,
                ),
                token_config=TokenAlignerConfig(forward_matcher=DictionaryMatcher(dictionary)),
                token_descent_min_alignment_confidence=0.75,
                token_descent_max_candidates=4,
            ),
        ),
        source_lang="pl",
        target_lang="cs",
    )

    sentence_candidate = artifact.candidates[0]
    span_candidates = sentence_candidate.child_alignment_artifact.candidates
    with_tokens = [candidate for candidate in span_candidates if candidate.child_alignment_artifact is not None]
    assert with_tokens
    token_ids = [
        token_candidate.source_unit_ids[0]
        for candidate in with_tokens
        for token_candidate in candidate.child_alignment_artifact.candidates
    ]
    assert len(token_ids) == len(set(token_ids))
    assert any(candidate.recursion_stop_reason == "token_overlap_already_claimed" for candidate in span_candidates)


def test_align_paragraph_sentences_keeps_aligned_prefix_and_falls_back_on_residual_tail() -> None:
    source = _paragraph(
        "source-p-fallback",
        "Pierwsze zdanie. Jedno dlugie zdanie.",
        ["Pierwsze zdanie.", "Jedno dlugie zdanie."],
    )
    target = _paragraph(
        "target-p-fallback",
        "Prvni veta. Druha veta. Treti veta.",
        ["Prvni veta.", "Druha veta.", "Treti veta."],
    )
    backend = FakeEmbeddingBackend(
        {
            ("Pierwsze zdanie.", "Prvni veta."): 0.92,
            ("Jedno dlugie zdanie.", "Druha veta. Treti veta."): 0.81,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            supported_moves=((1, 1),),
        ),
        source_lang="pl",
        target_lang="cs",
    )

    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["source-p-fallback-s-0001"]
    assert artifact.candidates[0].target_unit_ids == ["target-p-fallback-s-0001"]
    tail_candidate = artifact.candidates[1]
    assert tail_candidate.source_unit_ids == ["source-p-fallback-s-0002"]
    assert tail_candidate.target_unit_ids == [
        "target-p-fallback-s-0002",
        "target-p-fallback-s-0003",
    ]
    assert tail_candidate.score_components["fallback_residual_block_alignment"] == 1.0
    assert tail_candidate.diagnostic_metadata["sentence_alignment_mode"] == "residual_tail_fallback"


def test_align_paragraph_sentences_supports_one_to_three_grouping() -> None:
    source = _paragraph("source-p-13", "Jedno dlugie zdanie.", ["Jedno dlugie zdanie."])
    target = _paragraph(
        "target-p-13",
        "Prvni cast. Druha cast. Treti cast.",
        ["Prvni cast.", "Druha cast.", "Treti cast."],
    )
    backend = FakeEmbeddingBackend(
        {
            ("Jedno dlugie zdanie.", "Prvni cast. Druha cast. Treti cast."): 0.93,
            ("Jedno dlugie zdanie.", "Prvni cast."): 0.20,
            ("Jedno dlugie zdanie.", "Druha cast."): 0.20,
            ("Jedno dlugie zdanie.", "Treti cast."): 0.20,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        source_lang="pl",
        target_lang="cs",
    )

    assert len(artifact.candidates) == 1
    candidate = artifact.candidates[0]
    assert candidate.source_unit_ids == ["source-p-13-s-0001"]
    assert candidate.target_unit_ids == [
        "target-p-13-s-0001",
        "target-p-13-s-0002",
        "target-p-13-s-0003",
    ]
    assert "fallback_residual_block_alignment" not in candidate.score_components


def test_align_paragraph_sentences_supports_three_to_one_grouping() -> None:
    source = _paragraph(
        "source-p-14",
        "Pierwsza czesc. Druga czesc. Trzecia czesc.",
        ["Pierwsza czesc.", "Druga czesc.", "Trzecia czesc."],
    )
    target = _paragraph("target-p-14", "Jedna dlouha veta.", ["Jedna dlouha veta."])
    backend = FakeEmbeddingBackend(
        {
            ("Pierwsza czesc. Druga czesc. Trzecia czesc.", "Jedna dlouha veta."): 0.92,
            ("Pierwsza czesc.", "Jedna dlouha veta."): 0.20,
            ("Druga czesc.", "Jedna dlouha veta."): 0.20,
            ("Trzecia czesc.", "Jedna dlouha veta."): 0.20,
        }
    )

    artifact = align_paragraph_sentences(
        source,
        target,
        backend,
        SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        source_lang="pl",
        target_lang="cs",
    )

    assert len(artifact.candidates) == 1
    candidate = artifact.candidates[0]
    assert candidate.source_unit_ids == [
        "source-p-14-s-0001",
        "source-p-14-s-0002",
        "source-p-14-s-0003",
    ]
    assert candidate.target_unit_ids == ["target-p-14-s-0001"]
    assert "fallback_residual_block_alignment" not in candidate.score_components
