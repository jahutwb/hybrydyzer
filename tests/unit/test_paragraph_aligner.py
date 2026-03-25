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
        self.calls: list[tuple[str, str]] = []

    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        self.calls.append((source_text, target_text))
        return self._scores.get((source_text, target_text), 0.05)

    def prepare_texts(self, texts: list[str]) -> None:
        return None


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


def test_align_chapter_paragraphs_uses_retrieval_band_instead_of_full_bruteforce() -> None:
    source = _chapter(
        "source-ch-004",
        4,
        "Chapter 4",
        [_paragraph(f"s4-p-{index:04d}", index, f"source {index}") for index in range(1, 7)],
    )
    target = _chapter(
        "target-ch-004",
        4,
        "Chapter 4",
        [_paragraph(f"t4-p-{index:04d}", index, f"target {index}") for index in range(1, 7)],
    )
    scores: dict[tuple[str, str], float] = {}
    for source_index in range(1, 7):
        for target_index in range(1, 7):
            score = 0.95 if source_index == target_index else 0.10
            if abs(source_index - target_index) == 1:
                score = 0.40
            scores[(f"source {source_index}", f"target {target_index}")] = score
    backend = FakeEmbeddingBackend(scores)

    artifact = align_chapter_paragraphs(
        source,
        target,
        backend,
        ParagraphAlignerConfig(
            retrieval_position_band=1,
            retrieval_top_k=1,
            local_band_padding=0,
        ),
    )

    assert len(artifact.candidates) == 6
    assert all(candidate.source_unit_ids == [f"s4-p-{index:04d}"] for index, candidate in enumerate(artifact.candidates, start=1))
    assert len(backend.calls) < 60


def test_align_chapter_paragraphs_auto_diagonal_band_skips_far_off_pairs() -> None:
    source = _chapter(
        "source-ch-004b",
        4,
        "Chapter 4B",
        [_paragraph(f"s4b-p-{index:04d}", index, f"source auto {index}") for index in range(1, 5)],
    )
    target = _chapter(
        "target-ch-004b",
        4,
        "Chapter 4B",
        [_paragraph(f"t4b-p-{index:04d}", index, f"target auto {index}") for index in range(1, 7)],
    )
    scores: dict[tuple[str, str], float] = {}
    for source_index in range(1, 5):
        for target_index in range(1, 7):
            score = 0.95 if abs((2 * source_index) - target_index) <= 1 else 0.10
            scores[(f"source auto {source_index}", f"target auto {target_index}")] = score
    scores[("source auto 1", "target auto 6")] = 0.999
    backend = FakeEmbeddingBackend(scores)

    artifact = align_chapter_paragraphs(
        source,
        target,
        backend,
        ParagraphAlignerConfig(
            retrieval_position_band=None,
            min_retrieval_position_band=1,
            retrieval_top_k=2,
            local_band_padding=1,
        ),
    )

    assert len(artifact.candidates) == 4
    assert ("source auto 1", "target auto 6") not in backend.calls
    assert all(candidate.score_components["position_prior"] > 0.4 for candidate in artifact.candidates)


def test_align_chapter_paragraphs_selects_stable_anchors_and_reports_them() -> None:
    source = _chapter(
        "source-ch-005",
        5,
        "Chapter 5",
        [
            _paragraph("s5-p-0001", 1, "anchor alpha 1900"),
            _paragraph("s5-p-0002", 2, "middle left"),
            _paragraph("s5-p-0003", 3, "middle right"),
            _paragraph("s5-p-0004", 4, "anchor omega 1914"),
        ],
    )
    target = _chapter(
        "target-ch-005",
        5,
        "Chapter 5",
        [
            _paragraph("t5-p-0001", 1, "kotva alpha 1900"),
            _paragraph("t5-p-0002", 2, "stred leva"),
            _paragraph("t5-p-0003", 3, "stred prava"),
            _paragraph("t5-p-0004", 4, "kotva omega 1914"),
        ],
    )
    backend = FakeEmbeddingBackend(
        {
            ("anchor alpha 1900", "kotva alpha 1900"): 0.99,
            ("middle left", "stred leva"): 0.83,
            ("middle right", "stred prava"): 0.84,
            ("anchor omega 1914", "kotva omega 1914"): 0.99,
        }
    )

    artifact = align_chapter_paragraphs(
        source,
        target,
        backend,
        ParagraphAlignerConfig(
            retrieval_position_band=1,
            retrieval_top_k=2,
            anchor_min_score=0.85,
            anchor_min_embedding_similarity=0.95,
        ),
    )

    anchor_candidates = [
        candidate for candidate in artifact.candidates if candidate.score_components["anchor_selected"] == 1.0
    ]
    assert [candidate.source_unit_ids for candidate in anchor_candidates] == [["s5-p-0001"], ["s5-p-0004"]]
    assert [candidate.target_unit_ids for candidate in anchor_candidates] == [["t5-p-0001"], ["t5-p-0004"]]


def test_align_chapter_paragraphs_local_dp_keeps_one_to_two_grouping_inside_band() -> None:
    source = _chapter(
        "source-ch-006",
        6,
        "Chapter 6",
        [
            _paragraph("s6-p-0001", 1, "prolog anchor"),
            _paragraph("s6-p-0002", 2, "long source block"),
            _paragraph("s6-p-0003", 3, "epilog anchor"),
        ],
    )
    target = _chapter(
        "target-ch-006",
        6,
        "Chapter 6",
        [
            _paragraph("t6-p-0001", 1, "prolog kotva"),
            _paragraph("t6-p-0002", 2, "long target part a"),
            _paragraph("t6-p-0003", 3, "long target part b"),
            _paragraph("t6-p-0004", 4, "epilog kotva"),
        ],
    )
    backend = FakeEmbeddingBackend(
        {
            ("prolog anchor", "prolog kotva"): 0.99,
            ("epilog anchor", "epilog kotva"): 0.99,
            ("long source block", "long target part a"): 0.44,
            ("long source block", "long target part b"): 0.45,
            ("long source block", "long target part a\n\nlong target part b"): 0.96,
        }
    )

    artifact = align_chapter_paragraphs(
        source,
        target,
        backend,
        ParagraphAlignerConfig(
            retrieval_position_band=1,
            retrieval_top_k=2,
            local_band_padding=1,
        ),
    )

    assert [candidate.source_unit_ids for candidate in artifact.candidates] == [
        ["s6-p-0001"],
        ["s6-p-0002"],
        ["s6-p-0003"],
    ]
    assert [candidate.target_unit_ids for candidate in artifact.candidates] == [
        ["t6-p-0001"],
        ["t6-p-0002", "t6-p-0003"],
        ["t6-p-0004"],
    ]


def test_align_chapter_paragraphs_does_not_promote_repeated_refrains_to_anchors() -> None:
    source = _chapter(
        "source-ch-007",
        7,
        "Chapter 7",
        [
            _paragraph("s7-p-0001", 1, "intro report 1900"),
            _paragraph("s7-p-0002", 2, "hop, hop, hop!"),
            _paragraph("s7-p-0003", 3, "bridge left unique"),
            _paragraph("s7-p-0004", 4, "hop, hop, hop!"),
            _paragraph("s7-p-0005", 5, "bridge right unique"),
            _paragraph("s7-p-0006", 6, "outro report 1914"),
        ],
    )
    target = _chapter(
        "target-ch-007",
        7,
        "Chapter 7",
        [
            _paragraph("t7-p-0001", 1, "uvod zprava 1900"),
            _paragraph("t7-p-0002", 2, "Hop, hop, hop!"),
            _paragraph("t7-p-0003", 3, "most vlevo jedinecny"),
            _paragraph("t7-p-0004", 4, "Hop, hop, hop!"),
            _paragraph("t7-p-0005", 5, "most vpravo jedinecny"),
            _paragraph("t7-p-0006", 6, "epilog zprava 1914"),
        ],
    )
    backend = FakeEmbeddingBackend(
        {
            ("intro report 1900", "uvod zprava 1900"): 0.99,
            ("hop, hop, hop!", "Hop, hop, hop!"): 0.999,
            ("bridge left unique", "most vlevo jedinecny"): 0.98,
            ("bridge right unique", "most vpravo jedinecny"): 0.98,
            ("outro report 1914", "epilog zprava 1914"): 0.99,
        }
    )

    artifact = align_chapter_paragraphs(
        source,
        target,
        backend,
        ParagraphAlignerConfig(
            retrieval_position_band=3,
            retrieval_top_k=3,
            local_band_padding=1,
            anchor_min_score=0.80,
            anchor_min_embedding_similarity=0.90,
        ),
    )

    anchor_candidates = [
        candidate for candidate in artifact.candidates if candidate.score_components["anchor_selected"] == 1.0
    ]
    assert [candidate.source_unit_ids for candidate in anchor_candidates] == [
        ["s7-p-0001"],
        ["s7-p-0003"],
        ["s7-p-0005"],
        ["s7-p-0006"],
    ]
    assert all(candidate.source_surface_text != "hop, hop, hop!" for candidate in anchor_candidates)
    assert all(candidate.score_components["repeat_penalty"] > 0.0 for candidate in artifact.candidates if candidate.source_surface_text == "hop, hop, hop!")
    assert all(
        candidate.diagnostic_metadata.get("anchor_rejected_reason") == "repeat_short_paragraph"
        for candidate in artifact.candidates
        if candidate.source_surface_text == "hop, hop, hop!"
    )
    refrain_candidates = [candidate for candidate in artifact.candidates if candidate.source_surface_text == "hop, hop, hop!"]
    assert [candidate.target_surface_text for candidate in refrain_candidates] == ["Hop, hop, hop!", "Hop, hop, hop!"]
