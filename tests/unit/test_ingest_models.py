import json

from hybrydyzer.models.ingest import ParsedCorpusSnapshot, SourceManifest
from hybrydyzer.paths import EXAMPLES_DIR


def test_source_manifest_example_loads_into_model() -> None:
    with (EXAMPLES_DIR / "source_manifest.example.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model = SourceManifest.model_validate(payload)

    assert model.source_lang == "pl"
    assert model.source_files[0].media_type == "application/epub+zip"


def test_parsed_corpus_snapshot_example_loads_into_model() -> None:
    with (EXAMPLES_DIR / "parsed_corpus_snapshot.example.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model = ParsedCorpusSnapshot.model_validate(payload)

    assert model.source_lang == "pl"
    assert len(model.chapters) == 1
    assert model.chapters[0].paragraphs[0].sentences[0].text
