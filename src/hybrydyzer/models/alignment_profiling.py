"""Auxiliary profiling sidecar for alignment runs."""

from __future__ import annotations

from .common import StrictModel


class AlignmentChapterProfiling(StrictModel):
    chapter_index: int
    source_paragraph_count: int = 0
    target_paragraph_count: int = 0
    source_sentence_count: int = 0
    target_sentence_count: int = 0
    paragraph_alignment_seconds: float = 0.0
    sentence_alignment_seconds: float = 0.0
    span_alignment_seconds: float = 0.0
    token_alignment_seconds: float = 0.0
    paragraph_candidate_count: int = 0
    sentence_candidate_count: int = 0
    sentence_group_count: int = 0
    span_source_candidate_count: int = 0
    span_target_candidate_count: int = 0
    span_pair_scored_count: int = 0
    span_candidate_count: int = 0
    token_source_count: int = 0
    token_target_count: int = 0
    token_pair_scored_count: int = 0
    token_candidate_count: int = 0


class AlignmentRunProfiling(StrictModel):
    source_snapshot_id: str
    target_snapshot_id: str
    chapter_profiles: list[AlignmentChapterProfiling]

    @property
    def total_seconds(self) -> float:
        return sum(
            profile.paragraph_alignment_seconds
            + profile.sentence_alignment_seconds
            + profile.span_alignment_seconds
            + profile.token_alignment_seconds
            for profile in self.chapter_profiles
        )
