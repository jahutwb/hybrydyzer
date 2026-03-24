"""Export selected Pydantic model schemas to the repository schema directory."""

from __future__ import annotations

import json

from hybrydyzer.models.ingest import ParsedCorpusSnapshot, SourceManifest
from hybrydyzer.paths import SCHEMAS_DIR


SCHEMA_EXPORTS = {
    "source_manifest.schema.json": SourceManifest,
    "parsed_corpus_snapshot.schema.json": ParsedCorpusSnapshot,
}


def main() -> None:
    SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, model in SCHEMA_EXPORTS.items():
        target_path = SCHEMAS_DIR / filename
        with target_path.open("w", encoding="utf-8") as handle:
            json.dump(model.model_json_schema(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
