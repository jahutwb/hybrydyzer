"""Paragraph alignment pipeline over a pair of parallel snapshots."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, align_chapter_paragraphs
from hybrydyzer.alignment.sentence_aligner import SentenceAlignerConfig, align_paragraph_sentences
from hybrydyzer.language_pairs.runtime import build_lexical_coverage_scorer
from hybrydyzer.models.alignment import AlignmentRunArtifact
from hybrydyzer.models.ingest import Paragraph, ParsedCorpusSnapshot, Sentence
from hybrydyzer.profiles.loader import load_language_pair_profile


def run_paragraph_alignment_pipeline(
    source_snapshot: ParsedCorpusSnapshot,
    target_snapshot: ParsedCorpusSnapshot,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig | None = None,
    sentence_config: SentenceAlignerConfig | None = None,
    language_pair_profile_id: str | None = None,
    dictionary_override_path: Path | None = None,
    use_gpu: bool = True,
) -> AlignmentRunArtifact:
    """Align all chapter pairs 1:1 across two already-trimmed parallel snapshots."""

    if len(source_snapshot.chapters) != len(target_snapshot.chapters):
        msg = (
            "Parallel snapshots must expose the same number of chapters for 1:1 chapter alignment: "
            f"{len(source_snapshot.chapters)} != {len(target_snapshot.chapters)}"
        )
        raise ValueError(msg)

    resolved_config = config or ParagraphAlignerConfig()
    if language_pair_profile_id is not None:
        if resolved_config.lexical_scorer is not None:
            msg = "Provide either config.lexical_scorer or language_pair_profile_id, not both"
            raise ValueError(msg)
        profile = load_language_pair_profile(language_pair_profile_id)
        lexical_scorer = build_lexical_coverage_scorer(
            profile,
            dictionary_override_path=dictionary_override_path,
            use_gpu=use_gpu,
            semantic_similarity_adapter=embedding_backend.similarity,
        )
        resolved_config = replace(resolved_config, lexical_scorer=lexical_scorer)
    chapter_alignments = []
    for source_chapter, target_chapter in zip(
        source_snapshot.chapters, target_snapshot.chapters, strict=True
    ):
        if source_chapter.index != target_chapter.index:
            msg = (
                "Parallel snapshots must have matching chapter indices: "
                f"{source_chapter.index} != {target_chapter.index}"
            )
            raise ValueError(msg)
        chapter_alignment = align_chapter_paragraphs(
            source_chapter=source_chapter,
            target_chapter=target_chapter,
            embedding_backend=embedding_backend,
            config=resolved_config,
            source_lang=source_snapshot.source_lang,
            target_lang=target_snapshot.source_lang,
        )
        if sentence_config is not None:
            _attach_sentence_alignments(
                chapter_alignment,
                source_chapter.paragraphs,
                target_chapter.paragraphs,
                embedding_backend=embedding_backend,
                sentence_config=sentence_config,
                source_lang=source_snapshot.source_lang,
                target_lang=target_snapshot.source_lang,
            )
        chapter_alignments.append(chapter_alignment)

    return AlignmentRunArtifact(
        artifact_id=f"{source_snapshot.snapshot_id}__{target_snapshot.snapshot_id}__paragraph_alignment",
        source_lang=source_snapshot.source_lang,
        target_lang=target_snapshot.source_lang,
        alignment_level="paragraph",
        source_snapshot_id=source_snapshot.snapshot_id,
        target_snapshot_id=target_snapshot.snapshot_id,
        chapter_alignments=chapter_alignments,
    )


def _attach_sentence_alignments(
    chapter_alignment,
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    *,
    embedding_backend: EmbeddingBackend,
    sentence_config: SentenceAlignerConfig,
    source_lang: str,
    target_lang: str,
) -> None:
    source_by_id = {paragraph.id: paragraph for paragraph in source_paragraphs}
    target_by_id = {paragraph.id: paragraph for paragraph in target_paragraphs}

    for candidate in chapter_alignment.candidates:
        source_group = [source_by_id[paragraph_id] for paragraph_id in candidate.source_unit_ids]
        target_group = [target_by_id[paragraph_id] for paragraph_id in candidate.target_unit_ids]
        source_block = _compose_paragraph_block(
            paragraph_id=f"{candidate.candidate_id}__source_block",
            paragraphs=source_group,
        )
        target_block = _compose_paragraph_block(
            paragraph_id=f"{candidate.candidate_id}__target_block",
            paragraphs=target_group,
        )
        candidate.child_alignment_artifact = align_paragraph_sentences(
            source_block,
            target_block,
            embedding_backend,
            sentence_config,
            source_lang=source_lang,
            target_lang=target_lang,
        )


def _compose_paragraph_block(paragraph_id: str, paragraphs: list[Paragraph]) -> Paragraph:
    parts: list[str] = []
    sentences: list[Sentence] = []
    cursor = 0
    sentence_index = 1

    for paragraph_index, paragraph in enumerate(paragraphs):
        if paragraph_index > 0:
            parts.append("\n\n")
            cursor += 2
        parts.append(paragraph.text)
        paragraph_base = cursor
        cursor += len(paragraph.text)
        for sentence in paragraph.sentences:
            sentences.append(
                Sentence(
                    id=f"{paragraph_id}-s-{sentence_index:04d}",
                    index=sentence_index,
                    text=sentence.text,
                    char_start=paragraph_base + sentence.char_start,
                    char_end=paragraph_base + sentence.char_end,
                )
            )
            sentence_index += 1

    text = "".join(parts)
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
