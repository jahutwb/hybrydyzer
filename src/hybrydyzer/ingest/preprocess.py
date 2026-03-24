"""Preprocess helpers for trimming snapshots to the common parallel range."""

from __future__ import annotations

from hybrydyzer.models.ingest import Chapter, ParallelTextScope, ParsedCorpusSnapshot, SourceSpan
from hybrydyzer.models.profiles import BookProfile


def apply_book_parallel_scope(
    snapshot: ParsedCorpusSnapshot, book_profile: BookProfile
) -> ParsedCorpusSnapshot:
    """Trim a parsed snapshot to the language-specific parallel range from a book profile."""

    scope = book_profile.parallel_text_scopes.get(snapshot.source_lang)
    if scope is None:
        msg = (
            f"Book profile {book_profile.book_profile_id} does not define a parallel scope for "
            f"{snapshot.source_lang}"
        )
        raise ValueError(msg)
    return apply_parallel_text_scope(snapshot, scope)


def apply_parallel_text_scope(
    snapshot: ParsedCorpusSnapshot, parallel_text_scope: ParallelTextScope
) -> ParsedCorpusSnapshot:
    """Trim a snapshot to the provided common source span."""

    common_source_span = parallel_text_scope.common_source_span
    if common_source_span is None:
        return snapshot.model_copy(deep=True)

    trimmed_chapters = _trim_chapters(snapshot.chapters, common_source_span)
    metadata = snapshot.metadata.model_copy(
        update={"parallel_text_scope": parallel_text_scope.model_copy(deep=True)},
        deep=True,
    )
    return snapshot.model_copy(update={"metadata": metadata, "chapters": trimmed_chapters}, deep=True)


def _trim_chapters(chapters: list[Chapter], common_source_span: SourceSpan) -> list[Chapter]:
    paragraph_ids = [paragraph.id for chapter in chapters for paragraph in chapter.paragraphs]
    chapter_ids = [chapter.id for chapter in chapters]

    if common_source_span.unit_kind == "chapter":
        start_seen = common_source_span.start_unit_id not in chapter_ids
    else:
        start_seen = common_source_span.start_unit_id not in paragraph_ids
    trimmed: list[Chapter] = []

    for chapter in chapters:
        if common_source_span.unit_kind == "chapter":
            if chapter.id == common_source_span.start_unit_id:
                start_seen = True
            if not start_seen:
                continue
            trimmed.append(chapter.model_copy(deep=True))
            if chapter.id == common_source_span.end_unit_id:
                return trimmed
            continue

        paragraph_ids = [paragraph.id for paragraph in chapter.paragraphs]
        has_start = common_source_span.start_unit_id in paragraph_ids
        has_end = common_source_span.end_unit_id in paragraph_ids
        if has_start:
            start_seen = True
        if not start_seen:
            continue

        kept_paragraphs = []
        for paragraph in chapter.paragraphs:
            if paragraph.id == common_source_span.start_unit_id:
                start_seen = True
            if start_seen:
                kept_paragraphs.append(paragraph.model_copy(deep=True))
            if paragraph.id == common_source_span.end_unit_id:
                trimmed.append(chapter.model_copy(update={"paragraphs": kept_paragraphs}, deep=True))
                return trimmed

        if kept_paragraphs:
            trimmed.append(chapter.model_copy(update={"paragraphs": kept_paragraphs}, deep=True))

        if has_end:
            return trimmed

    msg = (
        "Common source span could not be resolved in snapshot "
        f"{common_source_span.start_unit_id}..{common_source_span.end_unit_id}"
    )
    raise ValueError(msg)
