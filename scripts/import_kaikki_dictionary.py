"""Import a Kaikki JSONL file into the local bilingual lemma dictionary format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrydyzer.dictionary.kaikki import (
    import_kaikki_bilingual_dictionary,
    merge_bilingual_dictionaries,
)
from hybrydyzer.dictionary.matcher import invert_bilingual_dictionary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--reverse-input-jsonl")
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    dictionary = import_kaikki_bilingual_dictionary(
        path=Path(args.input_jsonl),
        source_lang=args.source_lang,
        target_lang=args.target_lang,
    )
    if args.reverse_input_jsonl:
        reverse_source = import_kaikki_bilingual_dictionary(
            path=Path(args.reverse_input_jsonl),
            source_lang=args.target_lang,
            target_lang=args.source_lang,
        )
        dictionary = merge_bilingual_dictionaries(dictionary, invert_bilingual_dictionary(reverse_source))
    output_path = Path(args.output_json)
    output_path.write_text(
        json.dumps(dictionary.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output_path)


if __name__ == "__main__":
    main()
