from __future__ import annotations

from hybrydyzer.alignment.benchmark import ParagraphPairBenchmarkExample
from hybrydyzer.alignment.calibration import (
    ParagraphScoringCalibrationCandidate,
    evaluate_paragraph_scoring_candidates,
    select_best_paragraph_scoring_candidate,
)
from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.dictionary.matcher import DictionaryMatcher
from hybrydyzer.lemmatization import LemmatisedToken, LemmatizerBackend
from hybrydyzer.models.dictionary import BilingualLemmaDictionary


class FakeEmbeddingBackend(EmbeddingBackend):
    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        self._scores = scores

    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        return self._scores[(source_text, target_text)]

    def prepare_texts(self, texts: list[str]) -> None:
        return None


class FakeLemmatizer(LemmatizerBackend):
    def lemmatise(self, lang: str, text: str) -> list[LemmatisedToken]:
        return [LemmatisedToken(surface=text, lemma=text, pos="NOUN")]


def test_evaluate_paragraph_scoring_candidates_prefers_candidate_with_higher_form_similarity_weight() -> None:
    examples = [
        ParagraphPairBenchmarkExample(
            example_id="ex-1",
            chapter_index=1,
            source_paragraph_id="s1",
            target_paragraph_id="t1",
            source_text="wojak",
            target_text="voják",
            negative_target_texts=["hrad"],
        )
    ]
    backend = FakeEmbeddingBackend(
        {
            ("wojak", "voják"): 0.80,
            ("wojak", "hrad"): 0.95,
        }
    )

    def lexical_scorer_factory(form_threshold: float, semantic_threshold: float) -> LexicalCoverageScorer:
        dictionary = BilingualLemmaDictionary(
            dictionary_id="empty",
            source_lang="pl",
            target_lang="cs",
            entries={},
        )
        matcher = DictionaryMatcher(
            dictionary,
            semantic_similarity_adapter=lambda source, target: backend.similarity(source, target),
            soft_cognate_form_threshold=form_threshold,
            soft_cognate_semantic_threshold=semantic_threshold,
        )
        reverse_matcher = DictionaryMatcher(
            BilingualLemmaDictionary(
                dictionary_id="empty-reversed",
                source_lang="cs",
                target_lang="pl",
                entries={},
            ),
            semantic_similarity_adapter=lambda source, target: backend.similarity(target, source),
            soft_cognate_form_threshold=form_threshold,
            soft_cognate_semantic_threshold=semantic_threshold,
        )
        return LexicalCoverageScorer(
            source_lang="pl",
            target_lang="cs",
            lemmatizer=FakeLemmatizer(),
            forward_matcher=matcher,
            reverse_matcher=reverse_matcher,
        )

    candidates = [
        ParagraphScoringCalibrationCandidate(
            candidate_id="form-heavy",
            soft_cognate_form_threshold=0.55,
            soft_cognate_semantic_threshold=0.70,
            embedding_weight=0.70,
            length_weight=0.0,
            lexical_weight=0.0,
            form_similarity_weight=0.30,
            number_weight=0.0,
            anchor_weight=0.0,
        ),
        ParagraphScoringCalibrationCandidate(
            candidate_id="embedding-only",
            soft_cognate_form_threshold=0.90,
            soft_cognate_semantic_threshold=0.95,
            embedding_weight=0.70,
            length_weight=0.0,
            lexical_weight=0.0,
            form_similarity_weight=0.0,
            number_weight=0.0,
            anchor_weight=0.0,
        ),
    ]

    results = evaluate_paragraph_scoring_candidates(
        examples,
        embedding_backend=backend,
        lexical_scorer_factory=lexical_scorer_factory,
        candidates=candidates,
    )
    best = select_best_paragraph_scoring_candidate(results)

    assert best.candidate_id == "form-heavy"
    assert best.top1_accuracy == 1.0
