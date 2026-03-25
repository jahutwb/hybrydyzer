"""Token-level alignment inside an already matched span candidate."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.dictionary.matcher import DictionaryMatcher
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, CharacterSpan
from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken

_DEFAULT_CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})


@dataclass(frozen=True)
class TokenAlignerConfig:
    min_token_alignment_confidence: float = 0.75
    min_form_similarity: float = 0.55
    min_semantic_similarity: float = 0.75
    content_pos: frozenset[str] = _DEFAULT_CONTENT_POS
    forward_matcher: DictionaryMatcher | None = None
    negation_match_bonus: float = 0.12
    negation_mismatch_penalty: float = 0.12


def attach_token_alignment_to_span_candidate(
    span_candidate: AlignmentCandidate,
    *,
    source_sentence: AnalyzedSentence,
    target_sentence: AnalyzedSentence,
    embedding_backend: EmbeddingBackend,
    config: TokenAlignerConfig,
    source_sentence_base_offset: int = 0,
    target_sentence_base_offset: int = 0,
    source_lang: str = "source",
    target_lang: str = "target",
    profiler: AlignmentProfiler | None = None,
) -> None:
    source_tokens = _tokens_in_span(
        source_sentence,
        span_candidate.source_span,
        base_offset=source_sentence_base_offset,
        allowed_pos=config.content_pos,
    )
    target_tokens = _tokens_in_span(
        target_sentence,
        span_candidate.target_span,
        base_offset=target_sentence_base_offset,
        allowed_pos=config.content_pos,
    )

    attach_token_alignment_for_token_lists(
        span_candidate,
        source_tokens=source_tokens,
        target_tokens=target_tokens,
        embedding_backend=embedding_backend,
        config=config,
        source_base_offset=source_sentence_base_offset,
        target_base_offset=target_sentence_base_offset,
        source_lang=source_lang,
        target_lang=target_lang,
        profiler=profiler,
    )


def attach_token_alignment_for_token_lists(
    span_candidate: AlignmentCandidate,
    *,
    source_tokens: list[AnalyzedToken],
    target_tokens: list[AnalyzedToken],
    embedding_backend: EmbeddingBackend,
    config: TokenAlignerConfig,
    source_base_offset: int = 0,
    target_base_offset: int = 0,
    source_lang: str = "source",
    target_lang: str = "target",
    profiler: AlignmentProfiler | None = None,
) -> None:
    if profiler is not None:
        profiler.increment("token_source_count", len(source_tokens))
        profiler.increment("token_target_count", len(target_tokens))
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if callable(prepare_texts):
        prepare_texts(
            [token.surface for token in source_tokens] + [token.surface for token in target_tokens]
        )
    candidates: list[AlignmentCandidate] = []
    candidate_index = 0
    with profiler.stage("token_alignment_seconds") if profiler is not None else _nullcontext():
        for source_token in source_tokens:
            for target_token in target_tokens:
                if profiler is not None:
                    profiler.increment("token_pair_scored_count")
                score_components = _score_token_pair(source_token, target_token, embedding_backend, config)
                if score_components["total_score"] < config.min_token_alignment_confidence:
                    continue
                candidate_index += 1
                candidates.append(
                    AlignmentCandidate(
                        candidate_id=f"{span_candidate.candidate_id}__tok-{candidate_index:04d}",
                        candidate_type="token",
                        source_unit_ids=[_token_unit_id(span_candidate.source_unit_ids[0], source_token)],
                        target_unit_ids=[_token_unit_id(span_candidate.target_unit_ids[0], target_token)],
                        source_span=CharacterSpan(
                            char_start=source_base_offset + (source_token.char_start or 0),
                            char_end=source_base_offset + (source_token.char_end or 0),
                        ),
                        target_span=CharacterSpan(
                            char_start=target_base_offset + (target_token.char_start or 0),
                            char_end=target_base_offset + (target_token.char_end or 0),
                        ),
                        alignment_confidence=score_components["total_score"],
                        score_components=score_components,
                        source_surface_text=source_token.surface,
                        target_surface_text=target_token.surface,
                        source_lemmas=[source_token.lemma],
                        target_lemmas=[target_token.lemma],
                    )
                )

    if not candidates:
        span_candidate.recursion_stop_reason = "no_token_matches"
        return

    candidates.sort(key=lambda candidate: candidate.alignment_confidence, reverse=True)
    if profiler is not None:
        profiler.increment("token_candidate_count", len(candidates))
    span_candidate.child_alignment_artifact = AlignmentArtifact(
        artifact_id=f"{span_candidate.candidate_id}__token_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="token",
        source_parent_unit_id=span_candidate.candidate_id,
        target_parent_unit_id=span_candidate.candidate_id,
        candidates=candidates,
    )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _tokens_in_span(
    sentence: AnalyzedSentence,
    span: CharacterSpan,
    *,
    base_offset: int,
    allowed_pos: frozenset[str],
) -> list[AnalyzedToken]:
    tokens: list[AnalyzedToken] = []
    for token in sentence.tokens:
        if token.pos not in allowed_pos:
            continue
        if token.char_start is None or token.char_end is None:
            continue
        absolute_start = base_offset + token.char_start
        absolute_end = base_offset + token.char_end
        if absolute_start >= span.char_start and absolute_end <= span.char_end:
            tokens.append(token)
    return tokens


def _score_token_pair(
    source_token: AnalyzedToken,
    target_token: AnalyzedToken,
    embedding_backend: EmbeddingBackend,
    config: TokenAlignerConfig,
) -> dict[str, float]:
    source_lemma = source_token.lemma or source_token.surface
    target_lemma = target_token.lemma or target_token.surface
    dictionary_match_kind = "none"
    dictionary_match_score = 0.0
    if config.forward_matcher is not None:
        dictionary_match = config.forward_matcher.dictionary_match(source_lemma, target_lemma)
        dictionary_match_kind = dictionary_match.match_kind
        if dictionary_match.is_match:
            dictionary_match_score = 1.0
    normalized_lemma_match = 1.0 if _normalize(source_lemma) == _normalize(target_lemma) else 0.0
    normalized_surface_match = (
        1.0 if _normalize(source_token.surface) == _normalize(target_token.surface) else 0.0
    )
    form_similarity = max(
        _sequence_similarity(_normalize(source_lemma), _normalize(target_lemma)),
        _sequence_similarity(_normalize(source_token.surface), _normalize(target_token.surface)),
    )
    semantic_similarity = embedding_backend.similarity(source_token.surface, target_token.surface)
    lexical_match_score = max(dictionary_match_score, normalized_lemma_match, normalized_surface_match)
    if lexical_match_score == 0.0 and (
        form_similarity >= config.min_form_similarity
        and semantic_similarity >= config.min_semantic_similarity
    ):
        lexical_match_score = 0.85
    if (
        lexical_match_score == 0.0
        and semantic_similarity >= 0.9
        and source_token.pos is not None
        and source_token.pos == target_token.pos
    ):
        lexical_match_score = 0.9
    negation_polarity_match = _negation_polarity_match(source_token, target_token)
    total_score = (
        0.62 * lexical_match_score
        + 0.13 * form_similarity
        + 0.13 * semantic_similarity
        + config.negation_match_bonus * max(negation_polarity_match, 0.0)
        - config.negation_mismatch_penalty * max(-negation_polarity_match, 0.0)
    )
    if dictionary_match_score == 1.0 and negation_polarity_match >= 0.0:
        total_score = max(total_score, config.min_token_alignment_confidence + 0.01)
    return {
        "dictionary_match_score": dictionary_match_score,
        "dictionary_match_kind_score": dictionary_match_score,
        "lexical_match_score": lexical_match_score,
        "form_similarity": form_similarity,
        "embedding_similarity": semantic_similarity,
        "negation_polarity_match": max(negation_polarity_match, 0.0),
        "negation_polarity_conflict": max(-negation_polarity_match, 0.0),
        "total_score": total_score,
    }


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _sequence_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(a=left, b=right).ratio()


def _bigrams(text: str) -> set[str]:
    if len(text) == 1:
        return {text}
    return {text[index : index + 2] for index in range(len(text) - 1)}


def _token_unit_id(base_id: str, token: AnalyzedToken) -> str:
    return f"{base_id}#tok-{token.token_index:04d}"


def _negation_polarity_match(source_token: AnalyzedToken, target_token: AnalyzedToken) -> float:
    source_polarity = source_token.polarity
    target_polarity = target_token.polarity
    source_is_neg = source_polarity == "neg"
    target_is_neg = target_polarity == "neg"
    if source_is_neg and target_is_neg:
        return 1.0
    if source_is_neg != target_is_neg:
        return -1.0
    if source_polarity is None or target_polarity is None:
        return 0.0
    if source_polarity == target_polarity:
        return 1.0
    return -1.0
