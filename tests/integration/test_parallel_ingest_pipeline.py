from __future__ import annotations

import json
from pathlib import Path

from hybrydyzer.paths import RAW_TEXTS_DIR
from hybrydyzer.pipeline.parallel_ingest_pipeline import run_parallel_ingest_pipeline


def test_run_parallel_ingest_pipeline_writes_parallel_source_and_target(tmp_path: Path) -> None:
    output_dir = tmp_path / "parallel_out"

    result = run_parallel_ingest_pipeline(
        source_epub_path=RAW_TEXTS_DIR / "pl" / "Przygody_dobrego_wojaka_Szwejka.epub",
        source_lang="pl",
        target_epub_path=RAW_TEXTS_DIR / "cs" / "Osudy_dobrého_vojáka_Švejka_za_světové_války.epub",
        target_lang="cs",
        book_profile_id="szwejk",
        output_dir=output_dir,
        source_manifest_id="manifest_pl_szwejk",
        target_manifest_id="manifest_cs_szwejk",
        ingest_config_version=1,
    )

    assert result.source_parallel_snapshot_path.exists()
    assert result.target_parallel_snapshot_path.exists()

    source_parallel_payload = json.loads(result.source_parallel_snapshot_path.read_text(encoding="utf-8"))
    target_parallel_payload = json.loads(result.target_parallel_snapshot_path.read_text(encoding="utf-8"))

    assert source_parallel_payload["source_lang"] == "pl"
    assert target_parallel_payload["source_lang"] == "cs"
    assert len(source_parallel_payload["chapters"]) == 29
    assert len(target_parallel_payload["chapters"]) == 29
    assert source_parallel_payload["chapters"][-1]["paragraphs"][-1]["index"] == 393
    assert target_parallel_payload["chapters"][-1]["paragraphs"][-1]["index"] == 314
