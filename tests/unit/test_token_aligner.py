from __future__ import annotations

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.token_aligner import TokenAlignerConfig, attach_token_alignment_to_span_candidate
from hybrydyzer.dictionary.matcher import DictionaryMatcher
from hybrydyzer.models.dictionary import BilingualLemmaDictionary, LemmaTranslationEntry
from hybrydyzer.models.alignment import AlignmentCandidate, CharacterSpan
from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken


class FakeEmbeddingBackend(EmbeddingBackend):
    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        self._scores = scores
        self.prepared_batches: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        return self._scores.get((source_text, target_text), 0.0)

    def prepare_texts(self, texts: list[str]) -> None:
        self.prepared_batches.append(list(texts))


def test_attach_token_alignment_to_span_candidate_aligns_corresponding_words_inside_matched_span() -> None:
    source_sentence = AnalyzedSentence(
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
    target_sentence = AnalyzedSentence(
        index=1,
        text="Starý voják pije pivo dnes.",
        char_start=0,
        char_end=len("Starý voják pije pivo dnes."),
        tokens=(
            AnalyzedToken(1, 1, "Starý", "starý", "ADJ", 0, 5, 2, "amod"),
            AnalyzedToken(1, 2, "voják", "voják", "NOUN", 6, 11, 3, "nsubj"),
            AnalyzedToken(1, 3, "pije", "pít", "VERB", 12, 16, None, "root"),
            AnalyzedToken(1, 4, "pivo", "pivo", "NOUN", 17, 21, 3, "obj"),
            AnalyzedToken(1, 5, "dnes", "dnes", "ADV", 22, 26, 3, "advmod"),
            AnalyzedToken(1, 6, ".", ".", "PUNCT", 26, 27, 3, "punct"),
        ),
    )
    span_candidate = AlignmentCandidate(
        candidate_id="span-1",
        candidate_type="span",
        source_unit_ids=["sp-s-0001"],
        target_unit_ids=["tp-s-0001"],
        source_span=CharacterSpan(char_start=0, char_end=29),
        target_span=CharacterSpan(char_start=0, char_end=26),
        alignment_confidence=0.8,
        score_components={"total_score": 0.8},
        source_surface_text="Stary wojak pije piwo dzisiaj",
        target_surface_text="Starý voják pije pivo dnes",
        source_lemmas=[],
        target_lemmas=[],
    )
    backend = FakeEmbeddingBackend(
        {
            ("Stary", "Starý"): 0.857,
            ("wojak", "voják"): 0.775,
            ("pije", "pije"): 1.0,
            ("piwo", "pivo"): 0.833,
            ("dzisiaj", "dnes"): 0.877,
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
            "dzisiaj": LemmaTranslationEntry(source_lemma="dzisiaj", target_lemmas=["dnes"]),
        },
    )

    attach_token_alignment_to_span_candidate(
        span_candidate,
        source_sentence=source_sentence,
        target_sentence=target_sentence,
        embedding_backend=backend,
        config=TokenAlignerConfig(forward_matcher=DictionaryMatcher(dictionary)),
    )

    assert span_candidate.child_alignment_artifact is not None
    assert span_candidate.child_alignment_artifact.alignment_level == "token"
    assert {"Starý", "voják", "pije", "pivo", "dnes"} == {
        candidate.target_surface_text for candidate in span_candidate.child_alignment_artifact.candidates
    }
    token_scores = {
        candidate.target_surface_text: candidate.alignment_confidence
        for candidate in span_candidate.child_alignment_artifact.candidates
    }
    assert token_scores["pije"] > token_scores["Starý"] > token_scores["pivo"] > token_scores["voják"] > token_scores["dnes"]


def test_attach_token_alignment_to_span_candidate_marks_stop_reason_when_no_token_matches_exist() -> None:
    source_sentence = AnalyzedSentence(
        index=1,
        text="Ale nam kaszy nawarzyli.",
        char_start=0,
        char_end=len("Ale nam kaszy nawarzyli."),
        tokens=(
            AnalyzedToken(1, 1, "Ale", "ale", "PART", 0, 3, 4, "discourse"),
            AnalyzedToken(1, 2, "nam", "my", "PRON", 4, 7, 4, "iobj"),
            AnalyzedToken(1, 3, "kaszy", "kasza", "NOUN", 8, 13, 4, "obj"),
            AnalyzedToken(1, 4, "nawarzyli", "nawarzyć", "VERB", 14, 23, None, "root"),
            AnalyzedToken(1, 5, ".", ".", "PUNCT", 23, 24, 4, "punct"),
        ),
    )
    target_sentence = AnalyzedSentence(
        index=1,
        text="To nám zavařili.",
        char_start=0,
        char_end=len("To nám zavařili."),
        tokens=(
            AnalyzedToken(1, 1, "To", "to", "PRON", 0, 2, 3, "obj"),
            AnalyzedToken(1, 2, "nám", "my", "PRON", 3, 6, 3, "iobj"),
            AnalyzedToken(1, 3, "zavařili", "zavařit", "VERB", 7, 16, None, "root"),
            AnalyzedToken(1, 4, ".", ".", "PUNCT", 16, 17, 3, "punct"),
        ),
    )
    span_candidate = AlignmentCandidate(
        candidate_id="span-2",
        candidate_type="span",
        source_unit_ids=["sp-s-0002"],
        target_unit_ids=["tp-s-0002"],
        source_span=CharacterSpan(char_start=0, char_end=23),
        target_span=CharacterSpan(char_start=0, char_end=16),
        alignment_confidence=0.72,
        score_components={"total_score": 0.72},
        source_surface_text="Ale nam kaszy nawarzyli",
        target_surface_text="To nám zavařili",
        source_lemmas=[],
        target_lemmas=[],
    )
    backend = FakeEmbeddingBackend({("nam", "nám"): 0.0, ("kaszy", "zavařili"): 0.0})

    attach_token_alignment_to_span_candidate(
        span_candidate,
        source_sentence=source_sentence,
        target_sentence=target_sentence,
        embedding_backend=backend,
        config=TokenAlignerConfig(min_token_alignment_confidence=0.75),
    )

    assert span_candidate.child_alignment_artifact is None
    assert span_candidate.recursion_stop_reason == "no_token_matches"


def test_attach_token_alignment_to_span_candidate_uses_dictionary_match_for_today_dnes() -> None:
    source_sentence = AnalyzedSentence(
        index=1,
        text="dzisiaj.",
        char_start=0,
        char_end=len("dzisiaj."),
        tokens=(
            AnalyzedToken(1, 1, "dzisiaj", "dzisiaj", "ADV", 0, 7, None, "root"),
            AnalyzedToken(1, 2, ".", ".", "PUNCT", 7, 8, 1, "punct"),
        ),
    )
    target_sentence = AnalyzedSentence(
        index=1,
        text="dnes.",
        char_start=0,
        char_end=len("dnes."),
        tokens=(
            AnalyzedToken(1, 1, "dnes", "dnes", "ADV", 0, 4, None, "root"),
            AnalyzedToken(1, 2, ".", ".", "PUNCT", 4, 5, 1, "punct"),
        ),
    )
    span_candidate = AlignmentCandidate(
        candidate_id="span-3",
        candidate_type="span",
        source_unit_ids=["sp-s-0003"],
        target_unit_ids=["tp-s-0003"],
        source_span=CharacterSpan(char_start=0, char_end=7),
        target_span=CharacterSpan(char_start=0, char_end=4),
        alignment_confidence=0.8,
        score_components={"total_score": 0.8},
        source_surface_text="dzisiaj",
        target_surface_text="dnes",
        source_lemmas=[],
        target_lemmas=[],
    )
    dictionary = BilingualLemmaDictionary(
        dictionary_id="pl-cs-test",
        source_lang="pl",
        target_lang="cs",
        entries={
            "dzisiaj": LemmaTranslationEntry(source_lemma="dzisiaj", target_lemmas=["dnes"]),
        },
    )

    attach_token_alignment_to_span_candidate(
        span_candidate,
        source_sentence=source_sentence,
        target_sentence=target_sentence,
        embedding_backend=FakeEmbeddingBackend({("dzisiaj", "dnes"): 0.2}),
        config=TokenAlignerConfig(forward_matcher=DictionaryMatcher(dictionary)),
    )

    assert span_candidate.child_alignment_artifact is not None
    assert span_candidate.child_alignment_artifact.candidates[0].target_surface_text == "dnes"
    assert span_candidate.child_alignment_artifact.candidates[0].score_components["dictionary_match_score"] == 1.0
    assert 0.75 <= span_candidate.child_alignment_artifact.candidates[0].alignment_confidence < 1.0


def test_attach_token_alignment_to_span_candidate_prewarms_token_text_embeddings() -> None:
    source_sentence = AnalyzedSentence(
        index=1,
        text="Ala ma kota.",
        char_start=0,
        char_end=len("Ala ma kota."),
        tokens=(
            AnalyzedToken(1, 1, "Ala", "Ala", "PROPN", 0, 3, 2, "nsubj"),
            AnalyzedToken(1, 2, "ma", "mieć", "VERB", 4, 6, None, "root"),
            AnalyzedToken(1, 3, "kota", "kot", "NOUN", 7, 11, 2, "obj"),
            AnalyzedToken(1, 4, ".", ".", "PUNCT", 11, 12, 2, "punct"),
        ),
    )
    target_sentence = AnalyzedSentence(
        index=1,
        text="Alena ma kocoura.",
        char_start=0,
        char_end=len("Alena ma kocoura."),
        tokens=(
            AnalyzedToken(1, 1, "Alena", "Alena", "PROPN", 0, 5, 2, "nsubj"),
            AnalyzedToken(1, 2, "ma", "mít", "VERB", 6, 8, None, "root"),
            AnalyzedToken(1, 3, "kocoura", "kocour", "NOUN", 9, 16, 2, "obj"),
            AnalyzedToken(1, 4, ".", ".", "PUNCT", 16, 17, 2, "punct"),
        ),
    )
    span_candidate = AlignmentCandidate(
        candidate_id="span-4",
        candidate_type="span",
        source_unit_ids=["sp-s-0004"],
        target_unit_ids=["tp-s-0004"],
        source_span=CharacterSpan(char_start=0, char_end=11),
        target_span=CharacterSpan(char_start=0, char_end=16),
        alignment_confidence=0.8,
        score_components={"total_score": 0.8},
        source_surface_text="Ala ma kota",
        target_surface_text="Alena ma kocoura",
        source_lemmas=[],
        target_lemmas=[],
    )
    backend = FakeEmbeddingBackend(
        {
            ("Ala", "Alena"): 0.9,
            ("ma", "ma"): 1.0,
            ("kota", "kocoura"): 0.8,
        }
    )

    attach_token_alignment_to_span_candidate(
        span_candidate,
        source_sentence=source_sentence,
        target_sentence=target_sentence,
        embedding_backend=backend,
        config=TokenAlignerConfig(min_token_alignment_confidence=0.0),
    )

    assert backend.prepared_batches
    assert set(backend.prepared_batches[0]) >= {"Ala", "ma", "kota", "Alena", "kocoura"}


def test_attach_token_alignment_to_span_candidate_penalizes_bare_positive_verb_against_negated_target() -> None:
    source_sentence = AnalyzedSentence(
        index=1,
        text="podpalił",
        char_start=0,
        char_end=len("podpalił"),
        tokens=(
            AnalyzedToken(
                1,
                1,
                "podpalił",
                "podpalić",
                "VERB",
                0,
                8,
                None,
                "root",
                morph_features={},
                polarity=None,
            ),
        ),
    )
    target_sentence = AnalyzedSentence(
        index=1,
        text="nezapálil zapálil",
        char_start=0,
        char_end=len("nezapálil zapálil"),
        tokens=(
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
            AnalyzedToken(
                1,
                2,
                "zapálil",
                "zapálit",
                "VERB",
                11,
                18,
                None,
                "conj",
                morph_features={"Polarity": "Pos"},
                polarity="pos",
            ),
        ),
    )
    span_candidate = AlignmentCandidate(
        candidate_id="span-neg",
        candidate_type="span",
        source_unit_ids=["sp-s-neg"],
        target_unit_ids=["tp-s-neg"],
        source_span=CharacterSpan(char_start=0, char_end=8),
        target_span=CharacterSpan(char_start=0, char_end=18),
        alignment_confidence=0.9,
        score_components={"total_score": 0.9},
        source_surface_text="podpalił",
        target_surface_text="nezapálil zapálil",
        source_lemmas=[],
        target_lemmas=[],
    )
    dictionary = BilingualLemmaDictionary(
        dictionary_id="pl-cs-test-neg",
        source_lang="pl",
        target_lang="cs",
        entries={
            "podpalić": LemmaTranslationEntry(source_lemma="podpalić", target_lemmas=["zapálit"]),
        },
    )

    attach_token_alignment_to_span_candidate(
        span_candidate,
        source_sentence=source_sentence,
        target_sentence=target_sentence,
        embedding_backend=FakeEmbeddingBackend(
            {
                ("podpalił", "nezapálil"): 0.84,
                ("podpalił", "zapálil"): 0.90,
            }
        ),
        config=TokenAlignerConfig(
            min_token_alignment_confidence=0.0,
            forward_matcher=DictionaryMatcher(dictionary),
        ),
    )

    assert span_candidate.child_alignment_artifact is not None
    by_target = {
        candidate.target_surface_text: candidate
        for candidate in span_candidate.child_alignment_artifact.candidates
        if candidate.source_surface_text == "podpalił"
    }
    assert by_target["nezapálil"].score_components["negation_polarity_conflict"] == 1.0
    assert by_target["zapálil"].score_components["negation_polarity_conflict"] == 0.0
    assert by_target["nezapálil"].alignment_confidence < by_target["zapálil"].alignment_confidence
