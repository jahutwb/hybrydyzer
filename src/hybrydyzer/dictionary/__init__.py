"""Dictionary import and lookup helpers."""

from .kaikki import import_kaikki_bilingual_dictionary, merge_bilingual_dictionaries
from .loader import load_bilingual_dictionary
from .matcher import DictionaryMatcher, invert_bilingual_dictionary

__all__ = [
    "DictionaryMatcher",
    "import_kaikki_bilingual_dictionary",
    "invert_bilingual_dictionary",
    "load_bilingual_dictionary",
    "merge_bilingual_dictionaries",
]
