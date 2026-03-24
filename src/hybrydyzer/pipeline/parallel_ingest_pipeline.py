"""Pipeline orchestration for a source/target EPUB pair."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hybrydyzer.pipeline.ingest_pipeline import IngestPipelineResult, run_ingest_pipeline


@dataclass(frozen=True)
class ParallelIngestPipelineResult:
    source_result: IngestPipelineResult
    target_result: IngestPipelineResult
    source_parallel_snapshot_path: Path
    target_parallel_snapshot_path: Path


def run_parallel_ingest_pipeline(
    source_epub_path: Path,
    source_lang: str,
    target_epub_path: Path,
    target_lang: str,
    book_profile_id: str,
    output_dir: Path,
    source_manifest_id: str,
    target_manifest_id: str,
    ingest_config_version: int,
) -> ParallelIngestPipelineResult:
    """Run ingest/preprocess for both source and target EPUB inputs."""

    source_result = run_ingest_pipeline(
        epub_path=source_epub_path,
        source_lang=source_lang,
        book_profile_id=book_profile_id,
        output_dir=output_dir / "source",
        manifest_id=source_manifest_id,
        ingest_config_version=ingest_config_version,
    )
    target_result = run_ingest_pipeline(
        epub_path=target_epub_path,
        source_lang=target_lang,
        book_profile_id=book_profile_id,
        output_dir=output_dir / "target",
        manifest_id=target_manifest_id,
        ingest_config_version=ingest_config_version,
    )
    return ParallelIngestPipelineResult(
        source_result=source_result,
        target_result=target_result,
        source_parallel_snapshot_path=source_result.parallel_snapshot_path,
        target_parallel_snapshot_path=target_result.parallel_snapshot_path,
    )
