"""Load persisted bilingual dictionaries."""

from __future__ import annotations

import json
from pathlib import Path

from hybrydyzer.models.dictionary import BilingualLemmaDictionary


def load_bilingual_dictionary(path: Path) -> BilingualLemmaDictionary:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return BilingualLemmaDictionary.model_validate(payload)
