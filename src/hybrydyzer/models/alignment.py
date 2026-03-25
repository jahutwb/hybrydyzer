"""Pydantic contracts for alignment artifacts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import StrictModel


class CharacterSpan(StrictModel):
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class AlignmentCandidate(StrictModel):
    candidate_id: str
    candidate_type: Literal["paragraph", "sentence", "span", "token"]
    source_unit_ids: list[str]
    target_unit_ids: list[str]
    source_span: CharacterSpan
    target_span: CharacterSpan
    alignment_confidence: float
    score_components: dict[str, float]
    diagnostic_metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    source_surface_text: str
    target_surface_text: str
    source_lemmas: list[str] = Field(default_factory=list)
    target_lemmas: list[str] = Field(default_factory=list)
    child_alignment_artifact: AlignmentArtifact | None = None
    recursion_stop_reason: str | None = None


class AlignmentArtifact(StrictModel):
    artifact_id: str
    source_lang: str
    target_lang: str
    alignment_level: Literal["chapter", "paragraph", "sentence", "span", "token"]
    source_parent_unit_id: str
    target_parent_unit_id: str
    candidates: list[AlignmentCandidate]


class AlignmentRunArtifact(StrictModel):
    artifact_id: str
    source_lang: str
    target_lang: str
    alignment_level: Literal["paragraph"]
    source_snapshot_id: str
    target_snapshot_id: str
    chapter_alignments: list[AlignmentArtifact]


AlignmentCandidate.model_rebuild()
AlignmentArtifact.model_rebuild()
AlignmentRunArtifact.model_rebuild()
