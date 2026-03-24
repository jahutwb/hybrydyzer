from __future__ import annotations

from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.dictionary.kaikki import import_kaikki_bilingual_dictionary
from hybrydyzer.dictionary.matcher import DictionaryMatcher, invert_bilingual_dictionary
from hybrydyzer.lemmatization import LemmatisedToken, LemmatizerBackend
from hybrydyzer.models.dictionary import BilingualLemmaDictionary, LemmaTranslationEntry
from hybrydyzer.paths import REPO_ROOT


class FakeLemmatizer(LemmatizerBackend):
    def __init__(self, mapping: dict[tuple[str, str], list[LemmatisedToken]]) -> None:
        self._mapping = mapping

    def lemmatise(self, lang: str, text: str) -> list[LemmatisedToken]:
        return self._mapping[(lang, text)]


def test_lexical_coverage_scorer_uses_dictionary_matches_bidirectionally() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"
    forward = import_kaikki_bilingual_dictionary(fixture_path, "pl", "cs")
    reverse = invert_bilingual_dictionary(forward)
    scorer = LexicalCoverageScorer(
        source_lang="pl",
        target_lang="cs",
        lemmatizer=FakeLemmatizer(
            {
                ("pl", "dobry wojak"): [
                    LemmatisedToken(surface="dobry", lemma="dobry", pos="ADJ"),
                    LemmatisedToken(surface="wojak", lemma="wojak", pos="NOUN"),
                ],
                ("cs", "dobrý voják"): [
                    LemmatisedToken(surface="dobrý", lemma="dobrý", pos="ADJ"),
                    LemmatisedToken(surface="voják", lemma="voják", pos="NOUN"),
                ],
            }
        ),
        forward_matcher=DictionaryMatcher(forward),
        reverse_matcher=DictionaryMatcher(reverse),
    )

    result = scorer.score("dobry wojak", "dobrý voják")

    assert result.source_lemmas == ["dobry", "wojak"]
    assert result.target_lemmas == ["dobrý", "voják"]
    assert result.source_to_target_coverage == 1.0
    assert result.target_to_source_coverage == 1.0
    assert result.bidirectional_coverage == 1.0
    assert result.form_similarity_source2target >= 0.75
    assert result.form_similarity_target2source >= 0.75
    assert result.form_similarity_bidirectional >= 0.75


def test_lexical_coverage_scorer_returns_partial_coverage_when_only_one_lemma_matches() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"
    forward = import_kaikki_bilingual_dictionary(fixture_path, "pl", "cs")
    reverse = invert_bilingual_dictionary(forward)
    scorer = LexicalCoverageScorer(
        source_lang="pl",
        target_lang="cs",
        lemmatizer=FakeLemmatizer(
            {
                ("pl", "dobry wojak"): [
                    LemmatisedToken(surface="dobry", lemma="dobry", pos="ADJ"),
                    LemmatisedToken(surface="wojak", lemma="wojak", pos="NOUN"),
                ],
                ("cs", "dobrý hrad"): [
                    LemmatisedToken(surface="dobrý", lemma="dobrý", pos="ADJ"),
                    LemmatisedToken(surface="hrad", lemma="hrad", pos="NOUN"),
                ],
            }
        ),
        forward_matcher=DictionaryMatcher(forward),
        reverse_matcher=DictionaryMatcher(reverse),
    )

    result = scorer.score("dobry wojak", "dobrý hrad")

    assert result.source_to_target_coverage == 0.5
    assert result.target_to_source_coverage == 1.0
    assert result.bidirectional_coverage == 0.75
    assert result.form_similarity_source2target >= 1.0
    assert result.form_similarity_target2source >= 1.0


def test_lexical_coverage_ignores_out_of_dictionary_lemmas_and_exposes_form_similarity() -> None:
    forward = BilingualLemmaDictionary(
        dictionary_id="fixture",
        source_lang="pl",
        target_lang="cs",
        entries={
            "dobry": LemmaTranslationEntry(source_lemma="dobry", target_lemmas=["dobrý"]),
        },
    )
    reverse = invert_bilingual_dictionary(forward)
    scorer = LexicalCoverageScorer(
        source_lang="pl",
        target_lang="cs",
        lemmatizer=FakeLemmatizer(
            {
                ("pl", "dobry wojak"): [
                    LemmatisedToken(surface="dobry", lemma="dobry", pos="ADJ"),
                    LemmatisedToken(surface="wojak", lemma="wojak", pos="NOUN"),
                ],
                ("cs", "dobrý voják"): [
                    LemmatisedToken(surface="dobrý", lemma="dobrý", pos="ADJ"),
                    LemmatisedToken(surface="voják", lemma="voják", pos="NOUN"),
                ],
            }
        ),
        forward_matcher=DictionaryMatcher(forward),
        reverse_matcher=DictionaryMatcher(reverse),
    )

    result = scorer.score("dobry wojak", "dobrý voják")

    assert result.source_to_target_coverage == 1.0
    assert result.target_to_source_coverage == 1.0
    assert result.bidirectional_coverage == 1.0
    assert result.form_similarity_source2target >= 0.6
    assert result.form_similarity_target2source >= 0.6
