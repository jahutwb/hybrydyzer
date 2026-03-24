from __future__ import annotations

from pathlib import Path

from hybrydyzer.alignment.benchmark import (
    build_paragraph_pair_benchmark_examples,
    evaluate_paragraph_pair_benchmark,
    load_paragraph_pair_benchmark_spec,
)
from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.ingest import apply_book_parallel_scope, build_source_manifest_from_epub, parse_epub_to_snapshot
from hybrydyzer.paths import PROFILES_DIR, RAW_TEXTS_DIR
from hybrydyzer.profiles.loader import load_book_profile


class ParagraphIdAwareBackend(EmbeddingBackend):
    @property
    def model_id(self) -> str:
        return "paragraph-id-aware"

    def similarity(self, source_text: str, target_text: str) -> float:
        source_head = source_text[:32]
        target_head = target_text[:32]
        if source_head == target_head:
            return 0.99
        return 0.20


def test_szwejk_embedding_benchmark_fixture_builds_examples_from_parallel_snapshots() -> None:
    profile = load_book_profile("szwejk")
    spec = load_paragraph_pair_benchmark_spec(
        PROFILES_DIR / "books" / "szwejk_embedding_benchmark.json"
    )

    source_snapshot = apply_book_parallel_scope(
        parse_epub_to_snapshot(
            build_source_manifest_from_epub(
                RAW_TEXTS_DIR / "pl" / "Przygody_dobrego_wojaka_Szwejka.epub",
                source_lang="pl",
                manifest_id="pl_fixture_benchmark",
                ingest_config_version=1,
            )
        ),
        profile,
    )
    target_snapshot = apply_book_parallel_scope(
        parse_epub_to_snapshot(
            build_source_manifest_from_epub(
                RAW_TEXTS_DIR / "cs" / "Osudy_dobrého_vojáka_Švejka_za_světové_války.epub",
                source_lang="cs",
                manifest_id="cs_fixture_benchmark",
                ingest_config_version=1,
            )
        ),
        profile,
    )

    examples = build_paragraph_pair_benchmark_examples(spec, source_snapshot, target_snapshot)

    assert len(examples) == 5
    assert examples[0].chapter_index == 1
    assert examples[-1].source_paragraph_id.endswith("ch-029-p-0393")
    assert examples[-1].target_paragraph_id.endswith("ch-029-p-0314")
    assert len(examples[-1].negative_target_texts) > 0


def test_szwejk_embedding_benchmark_fixture_is_evaluable_with_stub_backend() -> None:
    spec = load_paragraph_pair_benchmark_spec(
        PROFILES_DIR / "books" / "szwejk_embedding_benchmark.json"
    )
    profile = load_book_profile("szwejk")
    source_snapshot = apply_book_parallel_scope(
        parse_epub_to_snapshot(
            build_source_manifest_from_epub(
                RAW_TEXTS_DIR / "pl" / "Przygody_dobrego_wojaka_Szwejka.epub",
                source_lang="pl",
                manifest_id="pl_fixture_benchmark_eval",
                ingest_config_version=1,
            )
        ),
        profile,
    )
    target_snapshot = apply_book_parallel_scope(
        parse_epub_to_snapshot(
            build_source_manifest_from_epub(
                RAW_TEXTS_DIR / "cs" / "Osudy_dobrého_vojáka_Švejka_za_světové_války.epub",
                source_lang="cs",
                manifest_id="cs_fixture_benchmark_eval",
                ingest_config_version=1,
            )
        ),
        profile,
    )
    examples = build_paragraph_pair_benchmark_examples(spec, source_snapshot, target_snapshot)

    result = evaluate_paragraph_pair_benchmark(examples, ParagraphIdAwareBackend())

    assert result.example_count == 5
    assert 0.0 <= result.top1_accuracy <= 1.0
    assert 0.0 <= result.mean_reciprocal_rank <= 1.0
