"""Contracts for lemma-level bilingual dictionaries."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import StrictModel


class LemmaTranslationEntry(StrictModel):
    source_lemma: str
    target_lemmas: list[str] = Field(default_factory=list)
    pos: str | None = None


class BilingualLemmaDictionary(StrictModel):
    dictionary_id: str
    source_lang: str
    target_lang: str
    entries: dict[str, LemmaTranslationEntry]


class DictionaryMatchResult(StrictModel):
    is_match: bool
    match_kind: Literal["exact_dictionary", "normalized_dictionary", "soft_cognate", "none"]
    source_lemma: str
    target_lemma: str
