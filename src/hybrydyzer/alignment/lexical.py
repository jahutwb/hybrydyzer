"""Lemma- and dictionary-based lexical coverage scoring."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from hybrydyzer.dictionary.matcher import DictionaryMatcher
from hybrydyzer.lemmatization import LemmatizerBackend


@dataclass(frozen=True)
class LexicalCoverageResult:
    source_lemmas: list[str]
    target_lemmas: list[str]
    source_to_target_coverage: float
    target_to_source_coverage: float
    bidirectional_coverage: float
    form_similarity_source2target: float
    form_similarity_target2source: float
    form_similarity_bidirectional: float


@dataclass(frozen=True)
class LexicalCoverageScorer:
    source_lang: str
    target_lang: str
    lemmatizer: LemmatizerBackend
    forward_matcher: DictionaryMatcher
    reverse_matcher: DictionaryMatcher
    form_similarity_threshold: float = 0.55

    def __post_init__(self) -> None:
        object.__setattr__(self, "_lemma_cache", {})
        object.__setattr__(self, "_cache_lock", Lock())

    def score(self, source_text: str, target_text: str) -> LexicalCoverageResult:
        source_lemmas = self.lemmas_for_text(source_text, side="source")
        target_lemmas = self.lemmas_for_text(target_text, side="target")

        source_eligible = [
            source_lemma
            for source_lemma in source_lemmas
            if self.forward_matcher.has_source_lemma(source_lemma)
        ]
        target_eligible = [
            target_lemma
            for target_lemma in target_lemmas
            if self.reverse_matcher.has_source_lemma(target_lemma)
        ]

        source_hits = sum(
            any(
                self.forward_matcher.dictionary_match(source_lemma, target_lemma).is_match
                for target_lemma in target_lemmas
            )
            for source_lemma in source_eligible
        )
        target_hits = sum(
            any(
                self.reverse_matcher.dictionary_match(target_lemma, source_lemma).is_match
                for source_lemma in source_lemmas
            )
            for target_lemma in target_eligible
        )

        source_to_target_coverage = source_hits / len(source_eligible) if source_eligible else 0.0
        target_to_source_coverage = target_hits / len(target_eligible) if target_eligible else 0.0
        bidirectional_coverage = (source_to_target_coverage + target_to_source_coverage) / 2
        form_similarity_source2target = _mean_form_similarity(
            source_lemmas=source_lemmas,
            target_lemmas=target_lemmas,
            matcher=self.forward_matcher,
            threshold=self.form_similarity_threshold,
        )
        form_similarity_target2source = _mean_form_similarity(
            source_lemmas=target_lemmas,
            target_lemmas=source_lemmas,
            matcher=self.reverse_matcher,
            threshold=self.form_similarity_threshold,
        )
        form_similarity_bidirectional = (
            form_similarity_source2target + form_similarity_target2source
        ) / 2
        return LexicalCoverageResult(
            source_lemmas=source_lemmas,
            target_lemmas=target_lemmas,
            source_to_target_coverage=source_to_target_coverage,
            target_to_source_coverage=target_to_source_coverage,
            bidirectional_coverage=bidirectional_coverage,
            form_similarity_source2target=form_similarity_source2target,
            form_similarity_target2source=form_similarity_target2source,
            form_similarity_bidirectional=form_similarity_bidirectional,
        )

    def lemmas_for_text(self, text: str, *, side: str) -> list[str]:
        lang = self.source_lang if side == "source" else self.target_lang
        cache_key = (lang, text)
        with self._cache_lock:
            cached = self._lemma_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        lemmas = _unique_lemmas(token.lemma for token in self.lemmatizer.lemmatise(lang, text))
        with self._cache_lock:
            self._lemma_cache[cache_key] = tuple(lemmas)
        return list(lemmas)

    def prepare_texts(
        self,
        *,
        source_texts: list[str] | None = None,
        target_texts: list[str] | None = None,
    ) -> None:
        prepare_texts = getattr(self.lemmatizer, "prepare_texts", None)
        if callable(prepare_texts):
            if source_texts:
                prepare_texts(self.source_lang, list(dict.fromkeys(source_texts)))
            if target_texts:
                prepare_texts(self.target_lang, list(dict.fromkeys(target_texts)))


def _unique_lemmas(lemmas: list[str] | tuple[str, ...] | object) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw_lemma in lemmas:
        lemma = str(raw_lemma).strip()
        if not lemma:
            continue
        normalized = lemma.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(lemma)
    return ordered


def _mean_form_similarity(
    source_lemmas: list[str],
    target_lemmas: list[str],
    matcher: DictionaryMatcher,
    threshold: float,
) -> float:
    similarities: list[float] = []
    for source_lemma in source_lemmas:
        best_similarity = max(
            (matcher.form_similarity(source_lemma, target_lemma) for target_lemma in target_lemmas),
            default=0.0,
        )
        if best_similarity >= threshold:
            similarities.append(best_similarity)
    if not similarities:
        return 0.0
    return sum(similarities) / len(similarities)
