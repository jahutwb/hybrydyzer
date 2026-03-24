from __future__ import annotations

from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentRunArtifact
from hybrydyzer.pipeline.parallel_paragraph_alignment_pipeline import (
    ChapterRange,
    merge_alignment_run_artifacts,
    plan_chapter_ranges,
)


def test_plan_chapter_ranges_balances_contiguous_ranges() -> None:
    assert plan_chapter_ranges(29, 3) == [
        ChapterRange(1, 10),
        ChapterRange(11, 20),
        ChapterRange(21, 29),
    ]
    assert plan_chapter_ranges(2, 8) == [ChapterRange(1, 1), ChapterRange(2, 2)]


def test_merge_alignment_run_artifacts_keeps_all_chapters_in_order() -> None:
    first = _artifact("a", ["ch1", "ch2"])
    second = _artifact("a", ["ch3"])

    merged = merge_alignment_run_artifacts([first, second])

    assert [chapter.artifact_id for chapter in merged.chapter_alignments] == ["ch1", "ch2", "ch3"]


def _artifact(artifact_id: str, chapter_ids: list[str]) -> AlignmentRunArtifact:
    return AlignmentRunArtifact(
        artifact_id=artifact_id,
        source_lang="pl",
        target_lang="cs",
        alignment_level="paragraph",
        source_snapshot_id="source",
        target_snapshot_id="target",
        chapter_alignments=[
            AlignmentArtifact(
                artifact_id=chapter_id,
                source_lang="pl",
                target_lang="cs",
                alignment_level="paragraph",
                source_parent_unit_id=f"source-{chapter_id}",
                target_parent_unit_id=f"target-{chapter_id}",
                candidates=[],
            )
            for chapter_id in chapter_ids
        ],
    )
