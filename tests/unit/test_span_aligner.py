from __future__ import annotations

from hybrydyzer.alignment.span_aligner import (
    _negation_polarity_signal,
    _score_span_pair,
)
from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig
from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.dictionary.matcher import DictionaryMatcher
from hybrydyzer.models.dictionary import BilingualLemmaDictionary, LemmaTranslationEntry
from hybrydyzer.text_analysis import AnalyzedToken


class FakeEmbeddingBackend(EmbeddingBackend):
    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        return {
            ("nie podpalił", "nezapálil"): 0.82,
            ("podpalił", "nezapálil"): 0.82,
        }.get((source_text, target_text), 0.0)

    def prepare_texts(self, texts: list[str]) -> None:
        return None


class FakeLemmaToken:
    def __init__(self, lemma: str) -> None:
        self.lemma = lemma


class FakeLemmatizer:
    def lemmatise(self, lang: str, text: str):
        mapping = {
            ("pl", "nie podpalił"): ["nie", "podpalić"],
            ("pl", "podpalił"): ["podpalić"],
            ("cs", "nezapálil"): ["zapálit"],
        }
        return [FakeLemmaToken(lemma) for lemma in mapping.get((lang, text), [])]


def _build_lexical_scorer() -> LexicalCoverageScorer:
    dictionary = BilingualLemmaDictionary(
        dictionary_id="pl-cs-neg-test",
        source_lang="pl",
        target_lang="cs",
        entries={
            "podpalić": LemmaTranslationEntry(source_lemma="podpalić", target_lemmas=["zapálit"]),
        },
    )
    return LexicalCoverageScorer(
        source_lang="pl",
        target_lang="cs",
        lemmatizer=FakeLemmatizer(),
        forward_matcher=DictionaryMatcher(dictionary),
        reverse_matcher=DictionaryMatcher(
            BilingualLemmaDictionary(
                dictionary_id="cs-pl-neg-test",
                source_lang="cs",
                target_lang="pl",
                entries={
                    "zapálit": LemmaTranslationEntry(
                        source_lemma="zapálit",
                        target_lemmas=["podpalić"],
                    ),
                },
            )
        ),
    )


def test_negation_polarity_signal_is_positive_only_when_source_span_contains_negation() -> None:
    source_tokens_with_neg = [
        AnalyzedToken(1, 1, "nie", "nie", "PART", 0, 3, 2, "advmod", morph_features={}, polarity="neg"),
        AnalyzedToken(1, 2, "podpalił", "podpalić", "VERB", 4, 12, None, "root", morph_features={}, polarity=None),
    ]
    source_tokens_without_neg = [
        AnalyzedToken(1, 1, "podpalił", "podpalić", "VERB", 0, 8, None, "root", morph_features={}, polarity=None),
    ]
    target_tokens_neg = [
        AnalyzedToken(
            1,
            1,
            "nezapálil",
            "zapálit",
            "VERB",
            0,
            10,
            None,
            "root",
            morph_features={"Polarity": "Neg"},
            polarity="neg",
        ),
    ]

    assert _negation_polarity_signal(source_tokens_with_neg, target_tokens_neg) == 1.0
    assert _negation_polarity_signal(source_tokens_without_neg, target_tokens_neg) == -1.0


def test_score_span_pair_rewards_negated_source_span_over_bare_positive_verb() -> None:
    embedding_backend = FakeEmbeddingBackend()
    paragraph_config = ParagraphAlignerConfig(lexical_scorer=_build_lexical_scorer())
    target_tokens = [
        AnalyzedToken(
            1,
            1,
            "nezapálil",
            "zapálit",
            "VERB",
            0,
            10,
            None,
            "root",
            morph_features={"Polarity": "Neg"},
            polarity="neg",
        ),
    ]

    with_neg = _score_span_pair(
        "nie podpalił",
        "nezapálil",
        source_tokens=[
            AnalyzedToken(1, 1, "nie", "nie", "PART", 0, 3, 2, "advmod", morph_features={}, polarity="neg"),
            AnalyzedToken(1, 2, "podpalił", "podpalić", "VERB", 4, 12, None, "root", morph_features={}, polarity=None),
        ],
        target_tokens=target_tokens,
        embedding_backend=embedding_backend,
        paragraph_config=paragraph_config,
    )
    without_neg = _score_span_pair(
        "podpalił",
        "nezapálil",
        source_tokens=[
            AnalyzedToken(1, 1, "podpalił", "podpalić", "VERB", 0, 8, None, "root", morph_features={}, polarity=None),
        ],
        target_tokens=target_tokens,
        embedding_backend=embedding_backend,
        paragraph_config=paragraph_config,
    )

    assert with_neg["negation_polarity_match"] == 1.0
    assert with_neg["negation_polarity_conflict"] == 0.0
    assert without_neg["negation_polarity_conflict"] == 1.0
    assert with_neg["total_score"] > without_neg["total_score"]
