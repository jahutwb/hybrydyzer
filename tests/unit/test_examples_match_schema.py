import json
from pathlib import Path

from hybrydyzer.models.hybridization import HybridizationPlan
from hybrydyzer.models.ingest import ParsedCorpusSnapshot, SourceManifest
from hybrydyzer.paths import SCHEMAS_DIR


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_ingest_schema_files_match_model_roots() -> None:
    schema_pairs = [
        ("source_manifest.schema.json", SourceManifest),
        ("parsed_corpus_snapshot.schema.json", ParsedCorpusSnapshot),
        ("hybridization_plan.schema.json", HybridizationPlan),
    ]

    for schema_name, model in schema_pairs:
        stored_schema = _load_json(SCHEMAS_DIR / schema_name)
        generated_schema = model.model_json_schema()

        assert stored_schema["title"] == generated_schema["title"]
        assert stored_schema["type"] == generated_schema["type"]
        assert stored_schema["required"] == generated_schema["required"]
        assert set(stored_schema["properties"]) == set(generated_schema["properties"])
