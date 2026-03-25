from __future__ import annotations

import json
from pathlib import Path

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig
from hybrydyzer.alignment.sentence_aligner import SentenceAlignerConfig, SpanAlignerConfig
from hybrydyzer.alignment.span_descent import SpanDescentConfig
from hybrydyzer.models.alignment import AlignmentArtifact
from hybrydyzer.models.ingest import Chapter, IngestMetadata, ParallelTextScope, Paragraph, ParsedCorpusSnapshot, Sentence
from hybrydyzer.paths import REPO_ROOT
from hybrydyzer.pipeline.paragraph_alignment_pipeline import (
    create_alignment_profiler,
    estimate_remaining_seconds,
    load_chapter_alignment_checkpoint,
    run_paragraph_alignment_pipeline,
    save_chapter_alignment_checkpoint,
    summarize_alignment_profiling,
)
from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken, TextAnalysis


class FakeEmbeddingBackend(EmbeddingBackend):
    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        custom_scores = {
            ("Stary wojak pije piwo.", "Starý voják pije pivo."): 0.95,
            ("Stary wojak", "Starý voják"): 0.93,
            ("piwo", "pivo"): 0.92,
        }
        if (source_text, target_text) in custom_scores:
            return custom_scores[(source_text, target_text)]
        return 0.95 if source_text[0].lower() == target_text[0].lower() else 0.1


class FakeAnalysisBackend:
    def __init__(self, analyses: dict[tuple[str, str], TextAnalysis]) -> None:
        self._analyses = analyses

    def analyze(self, lang: str, text: str) -> TextAnalysis:
        return self._analyses[(lang, text)]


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


def _paragraph_with_sentences(
    paragraph_id: str,
    index: int,
    text: str,
    sentence_texts: list[str],
) -> Paragraph:
    cursor = 0
    sentences: list[Sentence] = []
    for sentence_index, sentence_text in enumerate(sentence_texts, start=1):
        char_start = text.index(sentence_text, cursor)
        char_end = char_start + len(sentence_text)
        cursor = char_end
        sentences.append(
            Sentence(
                id=f"{paragraph_id}-s-{sentence_index:04d}",
                index=sentence_index,
                text=sentence_text,
                char_start=char_start,
                char_end=char_end,
            )
        )
    return Paragraph(
        id=paragraph_id,
        index=index,
        text=text,
        char_start=0,
        char_end=len(text),
        sentences=sentences,
        source_fragments=[],
        kind="paragraph",
    )


def _snapshot(snapshot_id: str, source_lang: str, chapter_id_prefix: str) -> ParsedCorpusSnapshot:
    return ParsedCorpusSnapshot(
        snapshot_id=snapshot_id,
        source_lang=source_lang,
        title="Fixture",
        metadata=IngestMetadata(
            manifest_id=f"{snapshot_id}-manifest",
            source_file_ids=["source"],
            parser="fixture",
            parser_version="1",
            parallel_text_scope=ParallelTextScope(scope_status="full"),
        ),
        chapters=[
            Chapter(
                id=f"{chapter_id_prefix}-ch-001",
                index=1,
                title="Chapter 1",
                label="Chapter 1",
                source_path=None,
                paragraphs=[
                    _paragraph(f"{chapter_id_prefix}-p-0001", 1, "alpha one"),
                    _paragraph(f"{chapter_id_prefix}-p-0002", 2, "beta two"),
                ],
            )
        ],
    )


def test_run_paragraph_alignment_pipeline_aligns_chapters_one_to_one() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    target_snapshot = ParsedCorpusSnapshot(
        snapshot_id="target",
        source_lang="cs",
        title="Fixture",
        metadata=IngestMetadata(
            manifest_id="target-manifest",
            source_file_ids=["target"],
            parser="fixture",
            parser_version="1",
            parallel_text_scope=ParallelTextScope(scope_status="full"),
        ),
        chapters=[
            Chapter(
                id="target-ch-001",
                index=1,
                title="Chapter 1",
                label="Chapter 1",
                source_path=None,
                paragraphs=[
                    _paragraph("target-p-0001", 1, "alfa jedna"),
                    _paragraph("target-p-0002", 2, "beta dva"),
                ],
            )
        ],
    )

    artifact = run_paragraph_alignment_pipeline(source_snapshot, target_snapshot, FakeEmbeddingBackend())

    assert artifact.alignment_level == "paragraph"
    assert len(artifact.chapter_alignments) == 1
    assert artifact.chapter_alignments[0].candidates[0].source_unit_ids == ["source-p-0001"]
    assert artifact.chapter_alignments[0].candidates[0].target_unit_ids == ["target-p-0001"]


def test_run_paragraph_alignment_pipeline_builds_lexical_scorer_from_profile() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    source_snapshot.chapters[0].paragraphs = [_paragraph("source-p-0001", 1, "dobry wojak")]
    target_snapshot = _snapshot("target", "cs", "target")
    target_snapshot.chapters[0].paragraphs = [_paragraph("target-p-0001", 1, "dobrý voják")]

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        language_pair_profile_id="pl-cs",
        dictionary_override_path=REPO_ROOT / "tests" / "fixtures" / "pl_cs_dictionary_sample.json",
        use_gpu=False,
    )

    score_components = artifact.chapter_alignments[0].candidates[0].score_components
    assert score_components["lexical_coverage_source2target"] == 1.0
    assert score_components["lexical_coverage_target2source"] == 1.0


def test_run_paragraph_alignment_pipeline_propagates_profile_lexical_scorer_to_sentence_level() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    source_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences("source-p-0001", 1, "dobry wojak.", ["dobry wojak."])
    ]
    target_snapshot = _snapshot("target", "cs", "target")
    target_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences("target-p-0001", 1, "dobrý voják.", ["dobrý voják."])
    ]

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        sentence_config=SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        language_pair_profile_id="pl-cs",
        dictionary_override_path=REPO_ROOT / "tests" / "fixtures" / "pl_cs_dictionary_sample.json",
        use_gpu=False,
    )

    sentence_score_components = (
        artifact.chapter_alignments[0]
        .candidates[0]
        .child_alignment_artifact.candidates[0]
        .score_components
    )
    assert sentence_score_components["lexical_coverage_source2target"] == 1.0
    assert sentence_score_components["lexical_coverage_target2source"] == 1.0


def test_run_paragraph_alignment_pipeline_attaches_sentence_alignment_to_paragraph_candidates() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    source_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences(
            "source-p-0001",
            1,
            "Ala ma kota. Kot ma Ale?",
            ["Ala ma kota.", "Kot ma Ale?"],
        )
    ]
    target_snapshot = _snapshot("target", "cs", "target")
    target_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences(
            "target-p-0001",
            1,
            "Alena ma kocku. Kocour zna Alenu?",
            ["Alena ma kocku.", "Kocour zna Alenu?"],
        )
    ]

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        sentence_config=SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
    )

    paragraph_candidate = artifact.chapter_alignments[0].candidates[0]
    assert paragraph_candidate.child_alignment_artifact is not None
    assert paragraph_candidate.child_alignment_artifact.alignment_level == "sentence"
    assert len(paragraph_candidate.child_alignment_artifact.candidates) == 2
    assert paragraph_candidate.child_alignment_artifact.candidates[0].source_unit_ids == [
        f"{paragraph_candidate.candidate_id}__source_block-s-0001"
    ]
    assert paragraph_candidate.child_alignment_artifact.candidates[0].target_unit_ids == [
        f"{paragraph_candidate.candidate_id}__target_block-s-0001"
    ]


def test_run_paragraph_alignment_pipeline_collects_profiling_sidecar() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    target_snapshot = ParsedCorpusSnapshot(
        snapshot_id="target",
        source_lang="cs",
        title="Fixture",
        metadata=IngestMetadata(
            manifest_id="target-manifest",
            source_file_ids=["target"],
            parser="fixture",
            parser_version="1",
            parallel_text_scope=ParallelTextScope(scope_status="full"),
        ),
        chapters=[
            Chapter(
                id="target-ch-001",
                index=1,
                title="Chapter 1",
                label="Chapter 1",
                source_path=None,
                paragraphs=[
                    _paragraph("target-p-0001", 1, "alfa jedna"),
                    _paragraph("target-p-0002", 2, "beta dva"),
                ],
            )
        ],
    )
    profiler = create_alignment_profiler(source_snapshot, target_snapshot)

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        sentence_config=SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        profiler=profiler,
    )

    summary = summarize_alignment_profiling(profiler.model())
    chapter_profile = profiler.model().chapter_profiles[0]

    assert artifact.chapter_alignments[0].alignment_level == "paragraph"
    assert chapter_profile.paragraph_candidate_count == 2
    assert chapter_profile.sentence_candidate_count == 2
    assert chapter_profile.paragraph_alignment_seconds >= 0.0
    assert chapter_profile.sentence_alignment_seconds >= 0.0
    assert summary["seconds_per_source_paragraph"] >= 0.0


def test_run_paragraph_alignment_pipeline_supports_parallel_lower_alignment_workers() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    source_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences("source-p-0001", 1, "Ala ma kota.", ["Ala ma kota."]),
        _paragraph_with_sentences("source-p-0002", 2, "Kot ma Ale.", ["Kot ma Ale."]),
    ]
    target_snapshot = _snapshot("target", "cs", "target")
    target_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences("target-p-0001", 1, "Alena ma kocku.", ["Alena ma kocku."]),
        _paragraph_with_sentences("target-p-0002", 2, "Kocour zna Alenu.", ["Kocour zna Alenu."]),
    ]

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        sentence_config=SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        lower_alignment_workers=2,
    )

    assert len(artifact.chapter_alignments[0].candidates) == 2
    for candidate in artifact.chapter_alignments[0].candidates:
        assert candidate.child_alignment_artifact is not None
        assert candidate.child_alignment_artifact.alignment_level == "sentence"


def test_run_paragraph_alignment_pipeline_reports_lower_alignment_progress() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    target_snapshot = ParsedCorpusSnapshot(
        snapshot_id="target",
        source_lang="cs",
        title="Fixture",
        metadata=IngestMetadata(
            manifest_id="target-manifest",
            source_file_ids=["target"],
            parser="fixture",
            parser_version="1",
            parallel_text_scope=ParallelTextScope(scope_status="full"),
        ),
        chapters=[
            Chapter(
                id="target-ch-001",
                index=1,
                title="Chapter 1",
                label="Chapter 1",
                source_path=None,
                paragraphs=[
                    _paragraph("target-p-0001", 1, "alfa jedna"),
                    _paragraph("target-p-0002", 2, "beta dva"),
                ],
            )
        ],
    )
    events: list[tuple[int, int, int, str]] = []

    run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        sentence_config=SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
        lower_alignment_progress_callback=lambda chapter_index, completed_candidates, total_candidates, candidate_id: events.append(
            (chapter_index, completed_candidates, total_candidates, candidate_id)
        ),
    )

    assert len(events) == 2
    assert events[-1][0] == 1
    assert events[-1][1] == 2
    assert events[-1][2] == 2


def test_run_paragraph_alignment_pipeline_builds_sentence_alignment_for_grouped_paragraph_blocks() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    source_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences("source-p-0001", 1, "Dlugie pierwsze.", ["Dlugie pierwsze."]),
        _paragraph_with_sentences("source-p-0002", 2, "Drugie.", ["Drugie."]),
    ]
    target_snapshot = _snapshot("target", "cs", "target")
    target_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences(
            "target-p-0001",
            1,
            "Prvni cast. Druha cast.",
            ["Prvni cast.", "Druha cast."],
        ),
    ]

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        config=ParagraphAlignerConfig(grouping_penalty=0.01),
        sentence_config=SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig()),
    )

    paragraph_candidate = artifact.chapter_alignments[0].candidates[0]
    assert paragraph_candidate.source_unit_ids == ["source-p-0001", "source-p-0002"]
    assert paragraph_candidate.target_unit_ids == ["target-p-0001"]
    assert paragraph_candidate.child_alignment_artifact is not None
    sentence_candidates = paragraph_candidate.child_alignment_artifact.candidates
    assert len(sentence_candidates) == 2
    assert sentence_candidates[0].source_unit_ids == [
        f"{paragraph_candidate.candidate_id}__source_block-s-0001",
    ]
    assert sentence_candidates[0].target_unit_ids == [
        f"{paragraph_candidate.candidate_id}__target_block-s-0001",
    ]
    assert sentence_candidates[1].source_unit_ids == [
        f"{paragraph_candidate.candidate_id}__source_block-s-0002",
    ]
    assert sentence_candidates[1].target_unit_ids == [
        f"{paragraph_candidate.candidate_id}__target_block-s-0002",
    ]


def test_run_paragraph_alignment_pipeline_attaches_span_alignment_below_sentence_when_enabled() -> None:
    source_snapshot = _snapshot("source", "pl", "source")
    source_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences(
            "source-p-0001",
            1,
            "Stary wojak pije piwo.",
            ["Stary wojak pije piwo."],
        )
    ]
    target_snapshot = _snapshot("target", "cs", "target")
    target_snapshot.chapters[0].paragraphs = [
        _paragraph_with_sentences(
            "target-p-0001",
            1,
            "Starý voják pije pivo.",
            ["Starý voják pije pivo."],
        )
    ]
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

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        FakeEmbeddingBackend(),
        sentence_config=SentenceAlignerConfig(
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
    )

    paragraph_candidate = artifact.chapter_alignments[0].candidates[0]
    sentence_candidate = paragraph_candidate.child_alignment_artifact.candidates[0]
    assert sentence_candidate.child_alignment_artifact is not None
    assert sentence_candidate.child_alignment_artifact.alignment_level == "span"
    assert sentence_candidate.recursion_stop_reason is None
    assert sentence_candidate.child_alignment_artifact.candidates[0].target_surface_text in {
        "Starý voják",
        "pivo",
        "voják pije",
        "pije pivo",
    }


def test_estimate_remaining_seconds_uses_completed_chapter_average() -> None:
    assert estimate_remaining_seconds([10.0, 20.0], remaining_chapters=3) == 45.0
    assert estimate_remaining_seconds([], remaining_chapters=3) is None
    assert estimate_remaining_seconds([5.0], remaining_chapters=0) == 0.0


def test_save_and_load_chapter_alignment_checkpoint_roundtrip(tmp_path: Path) -> None:
    artifact = AlignmentArtifact(
        artifact_id="chapter-001",
        source_lang="pl",
        target_lang="cs",
        alignment_level="paragraph",
        source_parent_unit_id="source-ch-001",
        target_parent_unit_id="target-ch-001",
        candidates=[],
    )

    checkpoint_path = save_chapter_alignment_checkpoint(
        output_dir=tmp_path,
        chapter_index=1,
        chapter_alignment=artifact,
    )

    assert checkpoint_path.name == "chapter_001.json"
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert payload["artifact_id"] == "chapter-001"

    loaded = load_chapter_alignment_checkpoint(checkpoint_path)
    assert loaded.artifact_id == artifact.artifact_id
    assert loaded.source_parent_unit_id == artifact.source_parent_unit_id
