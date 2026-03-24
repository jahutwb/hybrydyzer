"""Utilities to run the paragraph-pair embedding benchmark on Szwejk-like corpora."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hybrydyzer.alignment.benchmark import (
    ParagraphPairBenchmarkResult,
    build_paragraph_pair_benchmark_examples,
    evaluate_paragraph_pair_benchmark,
    load_paragraph_pair_benchmark_spec,
)
from hybrydyzer.alignment.embeddings import build_embedding_backend
from hybrydyzer.ingest import apply_book_parallel_scope, build_source_manifest_from_epub, parse_epub_to_snapshot
from hybrydyzer.models.ingest import ParsedCorpusSnapshot
from hybrydyzer.paths import PROFILES_DIR
from hybrydyzer.profiles.loader import load_book_profile


@dataclass(frozen=True)
class EmbeddingBenchmarkRunResult:
    source_snapshot: ParsedCorpusSnapshot
    target_snapshot: ParsedCorpusSnapshot
    results: list[ParagraphPairBenchmarkResult]


def run_szwejk_embedding_benchmark(
    source_epub_path: Path,
    source_lang: str,
    target_epub_path: Path,
    target_lang: str,
    book_profile_id: str,
    model_names: list[str],
    ingest_config_version: int = 1,
) -> EmbeddingBenchmarkRunResult:
    source_snapshot = _build_parallel_snapshot(
        epub_path=source_epub_path,
        source_lang=source_lang,
        manifest_id=f"{source_lang}_{book_profile_id}_embedding_benchmark",
        book_profile_id=book_profile_id,
        ingest_config_version=ingest_config_version,
    )
    target_snapshot = _build_parallel_snapshot(
        epub_path=target_epub_path,
        source_lang=target_lang,
        manifest_id=f"{target_lang}_{book_profile_id}_embedding_benchmark",
        book_profile_id=book_profile_id,
        ingest_config_version=ingest_config_version,
    )
    spec = load_paragraph_pair_benchmark_spec(
        PROFILES_DIR / "books" / f"{book_profile_id}_embedding_benchmark.json"
    )
    examples = build_paragraph_pair_benchmark_examples(spec, source_snapshot, target_snapshot)
    results = []
    for model_name in model_names:
        backend = build_embedding_backend(model_name)
        results.append(evaluate_paragraph_pair_benchmark(examples, backend))

    return EmbeddingBenchmarkRunResult(
        source_snapshot=source_snapshot,
        target_snapshot=target_snapshot,
        results=results,
    )


def _build_parallel_snapshot(
    epub_path: Path,
    source_lang: str,
    manifest_id: str,
    book_profile_id: str,
    ingest_config_version: int,
) -> ParsedCorpusSnapshot:
    book_profile = load_book_profile(book_profile_id)
    manifest = build_source_manifest_from_epub(
        epub_path=epub_path,
        source_lang=source_lang,
        manifest_id=manifest_id,
        ingest_config_version=ingest_config_version,
    )
    snapshot = parse_epub_to_snapshot(manifest)
    return apply_book_parallel_scope(snapshot, book_profile)
