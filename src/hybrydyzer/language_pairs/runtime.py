"""Runtime builders for language-pair profile resources."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.dictionary import (
    DictionaryMatcher,
    invert_bilingual_dictionary,
    load_bilingual_dictionary,
)
from hybrydyzer.lemmatization import StanzaLemmatizerBackend
from hybrydyzer.models.profiles import LanguagePairProfile
from hybrydyzer.paths import REPO_ROOT
from hybrydyzer.text_analysis import StanzaAnalysisBackend


def build_lexical_coverage_scorer(
    profile: LanguagePairProfile,
    *,
    dictionary_override_path: Path | None = None,
    use_gpu: bool = True,
    semantic_similarity_adapter: Callable[[str, str], float] | None = None,
    soft_cognate_form_threshold: float = 0.55,
    soft_cognate_semantic_threshold: float = 0.70,
) -> LexicalCoverageScorer:
    """Build a lexical coverage scorer from a language-pair profile."""

    if profile.lemmatizer_backend != "stanza":
        msg = (
            "Unsupported lemmatizer backend in language_pair_profile: "
            f"{profile.lemmatizer_backend!r}"
        )
        raise ValueError(msg)
    dictionary_path = _resolve_dictionary_path(profile, dictionary_override_path)
    dictionary = load_bilingual_dictionary(dictionary_path)
    if dictionary.source_lang != profile.source_lang or dictionary.target_lang != profile.target_lang:
        msg = (
            "Dictionary language directions do not match language_pair_profile: "
            f"{dictionary.source_lang}->{dictionary.target_lang} vs "
            f"{profile.source_lang}->{profile.target_lang}"
        )
        raise ValueError(msg)

    analysis_backend = StanzaAnalysisBackend(use_gpu=use_gpu)
    lemmatizer = StanzaLemmatizerBackend(analysis_backend=analysis_backend)
    forward_matcher = DictionaryMatcher(
        dictionary,
        semantic_similarity_adapter=semantic_similarity_adapter,
        soft_cognate_form_threshold=soft_cognate_form_threshold,
        soft_cognate_semantic_threshold=soft_cognate_semantic_threshold,
    )
    reverse_matcher = DictionaryMatcher(
        invert_bilingual_dictionary(dictionary),
        semantic_similarity_adapter=_reverse_similarity_adapter(semantic_similarity_adapter),
        soft_cognate_form_threshold=soft_cognate_form_threshold,
        soft_cognate_semantic_threshold=soft_cognate_semantic_threshold,
    )
    return LexicalCoverageScorer(
        source_lang=profile.source_lang,
        target_lang=profile.target_lang,
        lemmatizer=lemmatizer,
        forward_matcher=forward_matcher,
        reverse_matcher=reverse_matcher,
    )


def _resolve_dictionary_path(
    profile: LanguagePairProfile,
    dictionary_override_path: Path | None,
) -> Path:
    if dictionary_override_path is not None:
        return dictionary_override_path
    if profile.dictionary_resource_path is None:
        msg = (
            "language_pair_profile does not define dictionary_resource_path: "
            f"{profile.language_pair_profile_id}"
        )
        raise ValueError(msg)
    path = Path(profile.dictionary_resource_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _reverse_similarity_adapter(
    semantic_similarity_adapter: Callable[[str, str], float] | None,
) -> Callable[[str, str], float] | None:
    if semantic_similarity_adapter is None:
        return None

    def reversed_adapter(source_lemma: str, target_lemma: str) -> float:
        return semantic_similarity_adapter(target_lemma, source_lemma)

    return reversed_adapter
