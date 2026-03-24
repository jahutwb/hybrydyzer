import json
from pathlib import Path

from hybrydyzer.dictionary.loader import load_bilingual_dictionary
from hybrydyzer.models.dictionary import BilingualLemmaDictionary


def test_load_bilingual_dictionary_reads_saved_json(tmp_path: Path) -> None:
    path = tmp_path / "dictionary.json"
    payload = {
        "dictionary_id": "kaikki_pl_cs",
        "source_lang": "pl",
        "target_lang": "cs",
        "entries": {
            "wojak": {
                "source_lemma": "wojak",
                "target_lemmas": ["voják"],
                "pos": "noun",
            }
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    dictionary = load_bilingual_dictionary(path)

    assert isinstance(dictionary, BilingualLemmaDictionary)
    assert dictionary.entries["wojak"].target_lemmas == ["voják"]
