"""Ingest/preprocess pipeline orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hybrydyzer.ingest import (
    apply_book_parallel_scope,
    build_source_manifest_from_epub,
    parse_epub_to_snapshot,
)
from hybrydyzer.models.ingest import ParsedCorpusSnapshot, SourceManifest
from hybrydyzer.profiles.loader import load_book_profile


@dataclass(frozen=True)
class IngestPipelineResult:
    manifest_path: Path
    full_snapshot_path: Path
    parallel_snapshot_path: Path


def run_ingest_pipeline(
    epub_path: Path,
    source_lang: str,
    book_profile_id: str,
    output_dir: Path,
    manifest_id: str,
    ingest_config_version: int,
) -> IngestPipelineResult:
    """Generate manifest, full snapshot, and parallel-range snapshot for a single EPUB."""

    manifest = build_source_manifest_from_epub(
        epub_path=epub_path,
        source_lang=source_lang,
        manifest_id=manifest_id,
        ingest_config_version=ingest_config_version,
    )
    full_snapshot = parse_epub_to_snapshot(manifest)
    book_profile = load_book_profile(book_profile_id)
    parallel_snapshot = apply_book_parallel_scope(full_snapshot, book_profile)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "source_manifest.json"
    full_snapshot_path = output_dir / "parsed_corpus_snapshot.full.json"
    parallel_snapshot_path = output_dir / "parsed_corpus_snapshot.parallel.json"

    _write_model(manifest_path, manifest)
    _write_model(full_snapshot_path, full_snapshot)
    _write_model(parallel_snapshot_path, parallel_snapshot)

    return IngestPipelineResult(
        manifest_path=manifest_path,
        full_snapshot_path=full_snapshot_path,
        parallel_snapshot_path=parallel_snapshot_path,
    )


def _write_model(path: Path, model: SourceManifest | ParsedCorpusSnapshot) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(model.model_dump(mode="json"), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
