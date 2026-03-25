"""Paragraph alignment pipeline over a pair of parallel snapshots."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, align_chapter_paragraphs
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.alignment.sentence_aligner import SentenceAlignerConfig, align_paragraph_sentences
from hybrydyzer.language_pairs.runtime import build_lexical_coverage_scorer
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentRunArtifact
from hybrydyzer.models.alignment_profiling import AlignmentRunProfiling
from hybrydyzer.models.ingest import Paragraph, ParsedCorpusSnapshot, Sentence
from hybrydyzer.profiles.loader import load_language_pair_profile


ProgressCallback = Callable[[int, int, float, float | None], None]
LowerAlignmentProgressCallback = Callable[[int, int, int, str], None]


def run_paragraph_alignment_pipeline(
    source_snapshot: ParsedCorpusSnapshot,
    target_snapshot: ParsedCorpusSnapshot,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig | None = None,
    sentence_config: SentenceAlignerConfig | None = None,
    language_pair_profile_id: str | None = None,
    dictionary_override_path: Path | None = None,
    use_gpu: bool = True,
    progress_callback: ProgressCallback | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
    profiler: AlignmentProfiler | None = None,
    lower_alignment_workers: int = 1,
    lower_alignment_progress_callback: LowerAlignmentProgressCallback | None = None,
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
    resolved_sentence_config = _resolve_sentence_config(sentence_config, resolved_config)
    chapter_pairs = list(zip(source_snapshot.chapters, target_snapshot.chapters, strict=True))
    total_chapters = len(chapter_pairs)
    chapter_alignments: list[AlignmentArtifact] = []
    chapter_durations: list[float] = []
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for completed_chapters, (source_chapter, target_chapter) in enumerate(
        chapter_pairs,
        start=1,
    ):
        if source_chapter.index != target_chapter.index:
            msg = (
                "Parallel snapshots must have matching chapter indices: "
                f"{source_chapter.index} != {target_chapter.index}"
            )
            raise ValueError(msg)
        chapter_start = time.perf_counter()
        if profiler is not None:
            profiler.start_chapter(
                chapter_index=source_chapter.index,
                source_paragraph_count=len(source_chapter.paragraphs),
                target_paragraph_count=len(target_chapter.paragraphs),
                source_sentence_count=sum(len(paragraph.sentences) for paragraph in source_chapter.paragraphs),
                target_sentence_count=sum(len(paragraph.sentences) for paragraph in target_chapter.paragraphs),
            )
        checkpoint_path = (
            checkpoint_dir / f"chapter_{source_chapter.index:03d}.json"
            if checkpoint_dir is not None
            else None
        )
        if resume and checkpoint_path is not None and checkpoint_path.exists():
            chapter_alignment = load_chapter_alignment_checkpoint(checkpoint_path)
            elapsed_seconds = 0.0
        else:
            _warm_chapter_resources(
                source_chapter.paragraphs,
                target_chapter.paragraphs,
                resolved_config=resolved_config,
                resolved_sentence_config=resolved_sentence_config,
            )
            chapter_alignment = align_chapter_paragraphs(
                source_chapter=source_chapter,
                target_chapter=target_chapter,
                embedding_backend=embedding_backend,
                config=resolved_config,
                source_lang=source_snapshot.source_lang,
                target_lang=target_snapshot.source_lang,
                profiler=profiler,
            )
            if resolved_sentence_config is not None:
                _attach_sentence_alignments(
                    chapter_alignment,
                    source_chapter.paragraphs,
                    target_chapter.paragraphs,
                    embedding_backend=embedding_backend,
                    sentence_config=resolved_sentence_config,
                    source_lang=source_snapshot.source_lang,
                    target_lang=target_snapshot.source_lang,
                    profiler=profiler,
                    lower_alignment_workers=lower_alignment_workers,
                    chapter_index=source_chapter.index,
                    partial_checkpoint_path=checkpoint_path,
                    lower_alignment_progress_callback=lower_alignment_progress_callback,
                )
            if checkpoint_dir is not None:
                save_chapter_alignment_checkpoint(
                    output_dir=checkpoint_dir,
                    chapter_index=source_chapter.index,
                    chapter_alignment=chapter_alignment,
                )
            elapsed_seconds = time.perf_counter() - chapter_start
            chapter_durations.append(elapsed_seconds)
        chapter_alignments.append(chapter_alignment)
        if profiler is not None:
            profiler.finish_chapter()
        if progress_callback is not None:
            eta_seconds = estimate_remaining_seconds(
                chapter_durations,
                remaining_chapters=total_chapters - completed_chapters,
            )
            progress_callback(completed_chapters, total_chapters, elapsed_seconds, eta_seconds)

    return AlignmentRunArtifact(
        artifact_id=f"{source_snapshot.snapshot_id}__{target_snapshot.snapshot_id}__paragraph_alignment",
        source_lang=source_snapshot.source_lang,
        target_lang=target_snapshot.source_lang,
        alignment_level="paragraph",
        source_snapshot_id=source_snapshot.snapshot_id,
        target_snapshot_id=target_snapshot.snapshot_id,
        chapter_alignments=chapter_alignments,
    )


def create_alignment_profiler(
    source_snapshot: ParsedCorpusSnapshot,
    target_snapshot: ParsedCorpusSnapshot,
) -> AlignmentProfiler:
    return AlignmentProfiler(
        source_snapshot_id=source_snapshot.snapshot_id,
        target_snapshot_id=target_snapshot.snapshot_id,
    )


def summarize_alignment_profiling(profiling: AlignmentRunProfiling) -> dict[str, float | int]:
    chapter_profiles = profiling.chapter_profiles
    total_paragraphs = sum(profile.source_paragraph_count for profile in chapter_profiles)
    total_sentences = sum(profile.source_sentence_count for profile in chapter_profiles)
    total_token_candidates = sum(profile.token_candidate_count for profile in chapter_profiles)
    total_span_pairs = sum(profile.span_pair_scored_count for profile in chapter_profiles)
    total_seconds = profiling.total_seconds
    return {
        "chapter_count": len(chapter_profiles),
        "total_seconds": total_seconds,
        "seconds_per_source_paragraph": total_seconds / total_paragraphs if total_paragraphs else 0.0,
        "seconds_per_source_sentence": total_seconds / total_sentences if total_sentences else 0.0,
        "seconds_per_token_candidate": total_seconds / total_token_candidates if total_token_candidates else 0.0,
        "seconds_per_span_pair_scored": total_seconds / total_span_pairs if total_span_pairs else 0.0,
    }


def save_chapter_alignment_checkpoint(
    *,
    output_dir: Path,
    chapter_index: int,
    chapter_alignment: AlignmentArtifact,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"chapter_{chapter_index:03d}.json"
    checkpoint_path.write_text(
        json.dumps(chapter_alignment.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return checkpoint_path


def load_chapter_alignment_checkpoint(checkpoint_path: Path) -> AlignmentArtifact:
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    return AlignmentArtifact.model_validate(payload)


def estimate_remaining_seconds(
    completed_chapter_durations: list[float],
    *,
    remaining_chapters: int,
) -> float | None:
    if remaining_chapters <= 0:
        return 0.0
    if not completed_chapter_durations:
        return None
    average_duration = sum(completed_chapter_durations) / len(completed_chapter_durations)
    return average_duration * remaining_chapters


def _attach_sentence_alignments(
    chapter_alignment,
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    *,
    embedding_backend: EmbeddingBackend,
    sentence_config: SentenceAlignerConfig,
    source_lang: str,
    target_lang: str,
    profiler: AlignmentProfiler | None = None,
    lower_alignment_workers: int = 1,
    chapter_index: int | None = None,
    partial_checkpoint_path: Path | None = None,
    lower_alignment_progress_callback: LowerAlignmentProgressCallback | None = None,
) -> None:
    source_by_id = {paragraph.id: paragraph for paragraph in source_paragraphs}
    target_by_id = {paragraph.id: paragraph for paragraph in target_paragraphs}

    total_candidates = len(chapter_alignment.candidates)

    def build_child_alignment(candidate: object) -> AlignmentArtifact:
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
        return align_paragraph_sentences(
            source_block,
            target_block,
            embedding_backend,
            sentence_config,
            source_lang=source_lang,
            target_lang=target_lang,
            profiler=profiler,
        )

    def on_candidate_completed(candidate_index: int, candidate: object, child_alignment: AlignmentArtifact) -> None:
        candidate.child_alignment_artifact = child_alignment
        if partial_checkpoint_path is not None and chapter_index is not None:
            save_chapter_alignment_checkpoint(
                output_dir=partial_checkpoint_path.parent,
                chapter_index=chapter_index,
                chapter_alignment=chapter_alignment,
            )
        if lower_alignment_progress_callback is not None:
            lower_alignment_progress_callback(
                chapter_index or 0,
                candidate_index,
                total_candidates,
                candidate.candidate_id,
            )

    if lower_alignment_workers <= 1 or len(chapter_alignment.candidates) <= 1:
        for candidate_index, candidate in enumerate(chapter_alignment.candidates, start=1):
            child_alignment = build_child_alignment(candidate)
            on_candidate_completed(candidate_index, candidate, child_alignment)
        return

    with ThreadPoolExecutor(max_workers=lower_alignment_workers) as executor:
        futures = {
            executor.submit(build_child_alignment, candidate): (candidate_index, candidate)
            for candidate_index, candidate in enumerate(chapter_alignment.candidates, start=1)
        }
        for future in as_completed(futures):
            candidate_index, candidate = futures[future]
            on_candidate_completed(candidate_index, candidate, future.result())


def _warm_chapter_resources(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    *,
    resolved_config: ParagraphAlignerConfig,
    resolved_sentence_config: SentenceAlignerConfig | None,
) -> None:
    source_texts = [paragraph.text for paragraph in source_paragraphs]
    target_texts = [paragraph.text for paragraph in target_paragraphs]
    source_sentence_texts = [
        sentence.text
        for paragraph in source_paragraphs
        for sentence in paragraph.sentences
    ]
    target_sentence_texts = [
        sentence.text
        for paragraph in target_paragraphs
        for sentence in paragraph.sentences
    ]

    lexical_scorer = resolved_config.lexical_scorer
    if lexical_scorer is not None:
        lexical_scorer.prepare_texts(
            source_texts=source_texts + source_sentence_texts,
            target_texts=target_texts + target_sentence_texts,
        )

    if resolved_sentence_config is None or resolved_sentence_config.span_config is None:
        return

    analysis_backend = resolved_sentence_config.span_config.analysis_backend
    prepare_texts = getattr(analysis_backend, "prepare_texts", None)
    if callable(prepare_texts) and lexical_scorer is not None:
        prepare_texts(lexical_scorer.source_lang, source_texts + source_sentence_texts)
        prepare_texts(lexical_scorer.target_lang, target_texts + target_sentence_texts)


def _resolve_sentence_config(
    sentence_config: SentenceAlignerConfig | None,
    paragraph_config: ParagraphAlignerConfig,
) -> SentenceAlignerConfig | None:
    if sentence_config is None:
        return None

    resolved_sentence = sentence_config
    if (
        paragraph_config.lexical_scorer is not None
        and sentence_config.paragraph_config.lexical_scorer is None
    ):
        resolved_sentence = replace(resolved_sentence, paragraph_config=paragraph_config)

    if resolved_sentence.span_config is None:
        return resolved_sentence

    span_config = resolved_sentence.span_config
    resolved_span_paragraph_config = span_config.paragraph_config
    if resolved_span_paragraph_config is None or (
        paragraph_config.lexical_scorer is not None
        and resolved_span_paragraph_config.lexical_scorer is None
    ):
        resolved_span_paragraph_config = paragraph_config

    if resolved_span_paragraph_config is not span_config.paragraph_config:
        resolved_sentence = replace(
            resolved_sentence,
            span_config=replace(span_config, paragraph_config=resolved_span_paragraph_config),
        )
    return resolved_sentence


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
