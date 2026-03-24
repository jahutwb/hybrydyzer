import json

from hybrydyzer.ingest.preprocess import apply_book_parallel_scope
from hybrydyzer.models.ingest import ParsedCorpusSnapshot
from hybrydyzer.profiles.loader import load_book_profile
from hybrydyzer.paths import EXAMPLES_DIR


def test_apply_book_parallel_scope_trims_snapshot_to_profile_end() -> None:
    with (EXAMPLES_DIR / "parsed_corpus_snapshot.example.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    payload["chapters"] = [
        {
            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-028",
            "index": 28,
            "title": "Rozdział XXVIII",
            "label": "Rozdział XXVIII",
            "source_path": "Text/ch028.xhtml",
            "paragraphs": [
                {
                    "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-028-p-0001",
                    "index": 1,
                    "text": "Akapit 28.",
                    "char_start": 0,
                    "char_end": 10,
                    "source_fragments": [],
                    "kind": "paragraph",
                    "sentences": [
                        {
                            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-028-p-0001-s-0001",
                            "index": 1,
                            "text": "Akapit 28.",
                            "char_start": 0,
                            "char_end": 10,
                        }
                    ],
                }
            ],
        },
        {
            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029",
            "index": 29,
            "title": "Rozdział XXIX",
            "label": "Rozdział XXIX",
            "source_path": "Text/ch029.xhtml",
            "paragraphs": [
                {
                    "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0392",
                    "index": 392,
                    "text": "Akapit 392.",
                    "char_start": 0,
                    "char_end": 11,
                    "source_fragments": [],
                    "kind": "paragraph",
                    "sentences": [
                        {
                            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0392-s-0001",
                            "index": 1,
                            "text": "Akapit 392.",
                            "char_start": 0,
                            "char_end": 11,
                        }
                    ],
                },
                {
                    "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0393",
                    "index": 393,
                    "text": "Akapit 393.",
                    "char_start": 12,
                    "char_end": 23,
                    "source_fragments": [],
                    "kind": "paragraph",
                    "sentences": [
                        {
                            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0393-s-0001",
                            "index": 1,
                            "text": "Akapit 393.",
                            "char_start": 0,
                            "char_end": 11,
                        }
                    ],
                },
                {
                    "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0394",
                    "index": 394,
                    "text": "Akapit 394.",
                    "char_start": 24,
                    "char_end": 35,
                    "source_fragments": [],
                    "kind": "paragraph",
                    "sentences": [
                        {
                            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0394-s-0001",
                            "index": 1,
                            "text": "Akapit 394.",
                            "char_start": 0,
                            "char_end": 11,
                        }
                    ],
                },
            ],
        },
        {
            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-030",
            "index": 30,
            "title": "Rozdział XXX",
            "label": "Rozdział XXX",
            "source_path": "Text/ch030.xhtml",
            "paragraphs": [
                {
                    "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-030-p-0001",
                    "index": 1,
                    "text": "Akapit 30.",
                    "char_start": 0,
                    "char_end": 10,
                    "source_fragments": [],
                    "kind": "paragraph",
                    "sentences": [
                        {
                            "id": "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-030-p-0001-s-0001",
                            "index": 1,
                            "text": "Akapit 30.",
                            "char_start": 0,
                            "char_end": 10,
                        }
                    ],
                }
            ],
        },
    ]

    snapshot = ParsedCorpusSnapshot.model_validate(payload)
    profile = load_book_profile("szwejk")

    trimmed = apply_book_parallel_scope(snapshot, profile)

    assert len(trimmed.chapters) == 2
    assert [p.id for p in trimmed.chapters[-1].paragraphs] == [
        "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0392",
        "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0393",
    ]
    assert trimmed.metadata.parallel_text_scope.scope_status == "partial"
    assert trimmed.metadata.parallel_text_scope.common_source_span is not None
    assert trimmed.metadata.parallel_text_scope.common_source_span.end_unit_id == (
        "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0393"
    )
    assert [span.start_unit_id for span in trimmed.metadata.parallel_text_scope.excess_source_spans] == [
        "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0394",
        "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-030",
    ]
