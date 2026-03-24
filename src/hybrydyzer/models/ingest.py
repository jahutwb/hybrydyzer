"""Pydantic contracts for ingest and preprocess artifacts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import StrictModel


class EpubSourceProvenance(StrictModel):
    container_path: str
    package_document_path: str
    navigation_document_path: str | None = None
    unique_identifier: str | None = None


class SourceFile(StrictModel):
    file_id: str
    path: str
    media_type: str
    source_lang: str
    role: Literal["primary", "reference"]
    checksum_sha256: str | None = None
    byte_size: int | None = Field(default=None, ge=0)
    provenance: EpubSourceProvenance | None = None


class SourceManifest(StrictModel):
    manifest_id: str
    source_lang: str
    title: str
    source_files: list[SourceFile]
    ingest_config_version: int = Field(ge=1)
    notes: list[str] = Field(default_factory=list)


class SourceSpan(StrictModel):
    unit_kind: Literal["chapter", "paragraph", "sentence"]
    start_unit_id: str
    end_unit_id: str
    start_char_offset: int | None = Field(default=None, ge=0)
    end_char_offset: int | None = Field(default=None, ge=0)


class ParallelTextScope(StrictModel):
    scope_status: Literal["unknown", "full", "partial"]
    common_source_span: SourceSpan | None = None
    excess_source_spans: list[SourceSpan] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SourceFragment(StrictModel):
    source_path: str
    element_tag: str
    ordinal: int = Field(ge=0)
    text_offset_start: int = Field(ge=0)
    text_offset_end: int = Field(ge=0)


class Sentence(StrictModel):
    id: str
    index: int = Field(ge=0)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class Paragraph(StrictModel):
    id: str
    index: int = Field(ge=0)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    sentences: list[Sentence]
    source_fragments: list[SourceFragment] = Field(default_factory=list)
    kind: Literal["paragraph", "heading", "quote"] = "paragraph"


class Chapter(StrictModel):
    id: str
    index: int = Field(ge=0)
    title: str
    label: str | None = None
    source_path: str | None = None
    paragraphs: list[Paragraph]


class IngestMetadata(StrictModel):
    manifest_id: str
    source_file_ids: list[str]
    parser: str
    parser_version: str
    warnings: list[str] = Field(default_factory=list)
    primary_source_provenance: EpubSourceProvenance | None = None
    parallel_text_scope: ParallelTextScope


class ParsedCorpusSnapshot(StrictModel):
    snapshot_id: str
    source_lang: str
    title: str
    metadata: IngestMetadata
    chapters: list[Chapter]
