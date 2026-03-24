"""Helpers for parallel chapter-range paragraph alignment runs."""

from __future__ import annotations

from dataclasses import dataclass

from hybrydyzer.models.alignment import AlignmentRunArtifact


@dataclass(frozen=True)
class ChapterRange:
    chapter_from: int
    chapter_to: int


def plan_chapter_ranges(total_chapters: int, parallel_workers: int) -> list[ChapterRange]:
    if total_chapters <= 0:
        return []
    if parallel_workers <= 0:
        raise ValueError("parallel_workers must be >= 1")

    worker_count = min(parallel_workers, total_chapters)
    base_size, remainder = divmod(total_chapters, worker_count)
    ranges: list[ChapterRange] = []
    start = 1
    for worker_index in range(worker_count):
        size = base_size + (1 if worker_index < remainder else 0)
        end = start + size - 1
        ranges.append(ChapterRange(chapter_from=start, chapter_to=end))
        start = end + 1
    return ranges


def merge_alignment_run_artifacts(artifacts: list[AlignmentRunArtifact]) -> AlignmentRunArtifact:
    if not artifacts:
        raise ValueError("at least one artifact is required")
    first = artifacts[0]
    merged_chapters = []
    for artifact in artifacts:
        _assert_compatible(first, artifact)
        merged_chapters.extend(artifact.chapter_alignments)
    return AlignmentRunArtifact(
        artifact_id=first.artifact_id,
        source_lang=first.source_lang,
        target_lang=first.target_lang,
        alignment_level=first.alignment_level,
        source_snapshot_id=first.source_snapshot_id,
        target_snapshot_id=first.target_snapshot_id,
        chapter_alignments=merged_chapters,
    )


def _assert_compatible(expected: AlignmentRunArtifact, actual: AlignmentRunArtifact) -> None:
    if (
        expected.source_lang != actual.source_lang
        or expected.target_lang != actual.target_lang
        or expected.alignment_level != actual.alignment_level
        or expected.source_snapshot_id != actual.source_snapshot_id
        or expected.target_snapshot_id != actual.target_snapshot_id
    ):
        raise ValueError("alignment run artifacts are not compatible for merge")
