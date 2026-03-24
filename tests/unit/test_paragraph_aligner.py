from __future__ import annotations

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.alignment.paragraph_aligner import (
    ParagraphAlignerConfig,
    align_chapter_paragraphs,
)
from hybrydyzer.dictionary.kaikki import import_kaikki_bilingual_dictionary
from hybrydyzer.dictionary.matcher import DictionaryMatcher, invert_bilingual_dictionary
from hybrydyzer.lemmatization import LemmatisedToken, LemmatizerBackend
from hybrydyzer.models.ingest import Chapter, Paragraph, Sentence
from hybrydyzer.paths import REPO_ROOT


class FakeEmbeddingBackend(EmbeddingBackend):
    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        self._scores = scores

    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        return self._scores.get((source_text, target_text), 0.05)


class FakeLemmatizer(LemmatizerBackend):
    def __init__(self, mapping: dict[tuple[str, str], list[LemmatisedToken]]) -> None:
        self._mapping = mapping

    def lemmatise(self, lang: str, text: str) -> list[LemmatisedToken]:
        return self._mapping[(lang, text)]


def _paragraph(paragraph_id: str, index: int, text: str) -> Paragraph:
    return Paragraph(
        id=paragraph_id,
        index=index,
        text=text,
        char_start=0,
        char_end=len(text),
        sentences=[
            Sentence(
                id=f"{paragraph_id}-s-0001",
                index=1,
                text=text,
                char_start=0,
                char_end=len(text),
            )
        ],
        source_fragments=[],
        kind="paragraph",
    )


def _chapter(chapter_id: str, index: int, title: str, paragraphs: list[Paragraph]) -> Chapter:
    return Chapter(
        id=chapter_id,
        index=index,
        title=title,
        label=title,
        source_path=None,
        paragraphs=paragraphs,
    )


def test_align_chapter_paragraphs_prefers_monotonic_one_to_one_matches() -> None:
    source = _chapter(
        "source-ch-001",
        1,
        "Chapter 1",
        [
            _paragraph("s-p-0001", 1, "alpha one"),
            _paragraph("s-p-0002", 2, "beta two"),
        ],
    )
    target = _chapter(
        "target-ch-001",
        1,
        "Chapter 1",
        [
            _paragraph("t-p-0001", 1, "alfa jedna"),
            _paragraph("t-p-0002", 2, "beta dva"),
        ],
    )
    backend = FakeEmbeddingBackend(
        {
            ("alpha one", "alfa jedna"): 0.95,
            ("alpha one", "beta dva"): 0.20,
            ("beta two", "alfa jedna"): 0.15,
            ("beta two", "beta dva"): 0.96,
        }
    )

    artifact = align_chapter_paragraphs(source, target, backend, ParagraphAlignerConfig())

    assert artifact.alignment_level == "paragraph"
    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["s-p-0001"]
    assert artifact.candidates[0].target_unit_ids == ["t-p-0001"]
    assert artifact.candidates[1].source_unit_ids == ["s-p-0002"]
    assert artifact.candidates[1].target_unit_ids == ["t-p-0002"]
    assert artifact.candidates[0].score_components["embedding_similarity"] > 0.9
    assert artifact.candidates[0].score_components["lexical_coverage_bidirectional"] >= 0.0
    assert artifact.candidates[0].score_components["number_overlap"] == 0.0


def test_align_chapter_paragraphs_supports_one_to_two_grouping() -> None:
    source = _chapter(
        "source-ch-002",
        2,
        "Chapter 2",
        [
            _paragraph("s2-p-0001", 1, "long source block"),
            _paragraph("s2-p-0002", 2, "tail source"),
        ],
    )
    target = _chapter(
        "target-ch-002",
        2,
        "Chapter 2",
        [
            _paragraph("t2-p-0001", 1, "long target part a"),
            _paragraph("t2-p-0002", 2, "long target part b"),
            _paragraph("t2-p-0003", 3, "tail target"),
        ],
    )
    backend = FakeEmbeddingBackend(
        {
            ("long source block", "long target part a"): 0.40,
            ("long source block", "long target part b"): 0.45,
            ("long source block", "tail target"): 0.10,
            ("tail source", "long target part a"): 0.10,
            ("tail source", "long target part b"): 0.12,
            ("tail source", "tail target"): 0.93,
            ("long source block", "long target part a\n\nlong target part b"): 0.94,
            ("long source block", "long target part b\n\ntail target"): 0.22,
            ("long source block\n\ntail source", "long target part a"): 0.20,
            ("long source block\n\ntail source", "long target part a\n\nlong target part b"): 0.30,
            ("long source block\n\ntail source", "tail target"): 0.25,
            ("long source block\n\ntail source", "long target part b"): 0.20,
            ("tail source", "long target part a\n\nlong target part b"): 0.15,
            ("tail source", "long target part b\n\ntail target"): 0.25,
        }
    )

    artifact = align_chapter_paragraphs(source, target, backend, ParagraphAlignerConfig())

    assert len(artifact.candidates) == 2
    assert artifact.candidates[0].source_unit_ids == ["s2-p-0001"]
    assert artifact.candidates[0].target_unit_ids == ["t2-p-0001", "t2-p-0002"]
    assert artifact.candidates[1].source_unit_ids == ["s2-p-0002"]
    assert artifact.candidates[1].target_unit_ids == ["t2-p-0003"]


def test_align_chapter_paragraphs_can_use_lemma_dictionary_coverage() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"
    forward = import_kaikki_bilingual_dictionary(fixture_path, "pl", "cs")
    reverse = invert_bilingual_dictionary(forward)
    lexical_scorer = LexicalCoverageScorer(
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
    source = _chapter("source-ch-003", 3, "Chapter 3", [_paragraph("s3-p-0001", 1, "dobry wojak")])
    target = _chapter("target-ch-003", 3, "Chapter 3", [_paragraph("t3-p-0001", 1, "dobrý voják")])
    backend = FakeEmbeddingBackend({("dobry wojak", "dobrý voják"): 0.8})

    artifact = align_chapter_paragraphs(
        source,
        target,
        backend,
        ParagraphAlignerConfig(lexical_scorer=lexical_scorer),
    )

    assert artifact.candidates[0].score_components["lexical_coverage_source2target"] == 1.0
    assert artifact.candidates[0].score_components["lexical_coverage_target2source"] == 1.0
    assert artifact.candidates[0].score_components["lexical_coverage_bidirectional"] == 1.0
    assert artifact.candidates[0].score_components["form_similarity_bidirectional"] >= 0.75
