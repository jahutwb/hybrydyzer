"""Dictionary matching utilities for language-pair profiles."""

from __future__ import annotations

import unicodedata
from typing import Callable

from hybrydyzer.models.dictionary import (
    BilingualLemmaDictionary,
    DictionaryMatchResult,
    LemmaTranslationEntry,
)


class DictionaryMatcher:
    def __init__(
        self,
        dictionary: BilingualLemmaDictionary,
        *,
        semantic_similarity_adapter: Callable[[str, str], float] | None = None,
        soft_cognate_form_threshold: float = 0.55,
        soft_cognate_semantic_threshold: float = 0.70,
    ) -> None:
        self._dictionary = dictionary
        self._semantic_similarity_adapter = semantic_similarity_adapter
        self._soft_cognate_form_threshold = soft_cognate_form_threshold
        self._soft_cognate_semantic_threshold = soft_cognate_semantic_threshold
        self._normalized_index = {
            _normalize_lemma(source_lemma): {
                _normalize_lemma(target_lemma) for target_lemma in entry.target_lemmas
            }
            for source_lemma, entry in dictionary.entries.items()
        }

    def has_source_lemma(self, source_lemma: str) -> bool:
        if source_lemma in self._dictionary.entries:
            return True
        return _normalize_lemma(source_lemma) in self._normalized_index

    def dictionary_match(self, source_lemma: str, target_lemma: str) -> DictionaryMatchResult:
        entry = self._dictionary.entries.get(source_lemma)
        if entry is not None and target_lemma in entry.target_lemmas:
            return DictionaryMatchResult(
                is_match=True,
                match_kind="exact_dictionary",
                source_lemma=source_lemma,
                target_lemma=target_lemma,
            )

        normalized_source = _normalize_lemma(source_lemma)
        normalized_target = _normalize_lemma(target_lemma)
        if normalized_target in self._normalized_index.get(normalized_source, set()):
            return DictionaryMatchResult(
                is_match=True,
                match_kind="normalized_dictionary",
                source_lemma=source_lemma,
                target_lemma=target_lemma,
            )

        if self._semantic_similarity_adapter is not None:
            form_similarity = self.form_similarity(source_lemma, target_lemma)
            semantic_similarity = self._semantic_similarity_adapter(source_lemma, target_lemma)
            if (
                form_similarity >= self._soft_cognate_form_threshold
                and semantic_similarity >= self._soft_cognate_semantic_threshold
            ):
                return DictionaryMatchResult(
                    is_match=True,
                    match_kind="soft_cognate",
                    source_lemma=source_lemma,
                    target_lemma=target_lemma,
                )

        return DictionaryMatchResult(
            is_match=False,
            match_kind="none",
            source_lemma=source_lemma,
            target_lemma=target_lemma,
        )

    def form_similarity(self, source_lemma: str, target_lemma: str) -> float:
        normalized_source = _normalize_lemma(source_lemma)
        normalized_target = _normalize_lemma(target_lemma)
        return _sequence_similarity(normalized_source, normalized_target)


def _normalize_lemma(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _sequence_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_bigrams = _bigrams(left)
    right_bigrams = _bigrams(right)
    union = left_bigrams | right_bigrams
    if not union:
        return 0.0
    return len(left_bigrams & right_bigrams) / len(union)


def _bigrams(text: str) -> set[str]:
    if len(text) == 1:
        return {text}
    return {text[index : index + 2] for index in range(len(text) - 1)}


def invert_bilingual_dictionary(dictionary: BilingualLemmaDictionary) -> BilingualLemmaDictionary:
    inverted: dict[str, set[str]] = {}
    for source_lemma, entry in dictionary.entries.items():
        for target_lemma in entry.target_lemmas:
            inverted.setdefault(target_lemma, set()).add(source_lemma)
    return BilingualLemmaDictionary(
        dictionary_id=f"{dictionary.dictionary_id}_reversed",
        source_lang=dictionary.target_lang,
        target_lang=dictionary.source_lang,
        entries={
            source_lemma: LemmaTranslationEntry(
                source_lemma=source_lemma,
                target_lemmas=sorted(target_lemmas),
            )
            for source_lemma, target_lemmas in sorted(inverted.items())
        },
    )
