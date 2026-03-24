import json
from pathlib import Path

from hybrydyzer.paths import EXAMPLES_DIR


def test_examples_are_valid_json() -> None:
    for path in sorted(EXAMPLES_DIR.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            json.load(handle)

