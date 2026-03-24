from __future__ import annotations

import json
from pathlib import Path

from hybrydyzer.pipeline.ingest_pipeline import run_ingest_pipeline
from hybrydyzer.paths import RAW_TEXTS_DIR


def test_run_ingest_pipeline_writes_full_and_parallel_snapshots(tmp_path: Path) -> None:
    epub_path = RAW_TEXTS_DIR / "pl" / "Przygody_dobrego_wojaka_Szwejka.epub"
    output_dir = tmp_path / "out"

    result = run_ingest_pipeline(
        epub_path=epub_path,
        source_lang="pl",
        book_profile_id="szwejk",
        output_dir=output_dir,
        manifest_id="manifest_fixture_pl",
        ingest_config_version=1,
    )

    assert result.manifest_path.exists()
    assert result.full_snapshot_path.exists()
    assert result.parallel_snapshot_path.exists()

    manifest_payload = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    full_snapshot_payload = json.loads(result.full_snapshot_path.read_text(encoding="utf-8"))
    parallel_snapshot_payload = json.loads(result.parallel_snapshot_path.read_text(encoding="utf-8"))

    assert manifest_payload["manifest_id"] == "manifest_fixture_pl"
    assert full_snapshot_payload["metadata"]["parallel_text_scope"]["scope_status"] == "unknown"
    assert parallel_snapshot_payload["metadata"]["parallel_text_scope"]["scope_status"] == "partial"
    assert len(full_snapshot_payload["chapters"]) == 33
    assert len(parallel_snapshot_payload["chapters"]) == 29
    assert parallel_snapshot_payload["metadata"]["parallel_text_scope"]["common_source_span"][
        "end_unit_id"
    ] == "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0393"
