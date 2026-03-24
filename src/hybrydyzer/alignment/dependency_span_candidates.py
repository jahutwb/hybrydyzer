"""Dependency-subtree candidates for lower-level span alignment."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken

_DEFAULT_CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})
_EXCLUDED_SINGLE_TOKEN_DEPENDENCIES = frozenset({"amod", "det", "case", "cc", "mark", "cop", "aux"})


@dataclass(frozen=True)
class DependencySpanCandidateConfig:
    min_tokens: int = 1
    max_sentence_coverage_without_full_sentence: float = 0.8
    content_pos: frozenset[str] = _DEFAULT_CONTENT_POS


@dataclass(frozen=True)
class DependencySpanCandidate:
    root_token_index: int
    token_indices: tuple[int, ...]
    text: str
    char_start: int
    char_end: int
    coverage_ratio: float


def build_dependency_subtree_span_candidates(
    sentence: AnalyzedSentence,
    *,
    config: DependencySpanCandidateConfig | None = None,
) -> list[DependencySpanCandidate]:
    resolved_config = config or DependencySpanCandidateConfig()
    tokens = list(sentence.tokens)
    if not tokens:
        return []

    children_by_head: dict[int, list[int]] = defaultdict(list)
    for token in tokens:
        if token.head_token_index is not None:
            children_by_head[token.head_token_index].append(token.token_index)

    sentence_token_indices = {token.token_index for token in tokens if token.pos != "PUNCT"}
    candidates: list[DependencySpanCandidate] = []
    seen_signatures: set[tuple[int, ...]] = set()

    for token in tokens:
        if token.pos not in resolved_config.content_pos:
            continue

        subtree_indices = _collect_subtree(token.token_index, children_by_head)
        subtree_tokens = [
            item for item in tokens if item.token_index in subtree_indices and item.pos != "PUNCT"
        ]
        if len(subtree_tokens) < resolved_config.min_tokens:
            continue
        if (
            len(subtree_tokens) == 1
            and token.dependency_label in _EXCLUDED_SINGLE_TOKEN_DEPENDENCIES
        ):
            continue
        if not _is_contiguous(subtree_tokens):
            continue

        coverage_ratio = len(subtree_tokens) / len(sentence_token_indices) if sentence_token_indices else 0.0
        is_full_sentence = {item.token_index for item in subtree_tokens} == sentence_token_indices
        if is_full_sentence:
            continue
        if (
            token.dependency_label == "root"
            and coverage_ratio > resolved_config.max_sentence_coverage_without_full_sentence
        ):
            continue
        if (
            coverage_ratio > resolved_config.max_sentence_coverage_without_full_sentence
        ):
            continue

        char_start = min(item.char_start for item in subtree_tokens if item.char_start is not None)
        char_end = max(item.char_end for item in subtree_tokens if item.char_end is not None)
        if sentence.char_start is not None:
            relative_start = char_start - sentence.char_start
            relative_end = char_end - sentence.char_start
            text = sentence.text[relative_start:relative_end]
        else:
            text = " ".join(item.surface for item in subtree_tokens)

        _append_candidate(
            candidates,
            seen_signatures,
            root_token_index=token.token_index,
            token_indices=tuple(item.token_index for item in subtree_tokens),
            text=text,
            char_start=char_start,
            char_end=char_end,
            coverage_ratio=coverage_ratio,
        )

    non_punct_tokens = [token for token in tokens if token.pos != "PUNCT"]
    for start_index in range(len(non_punct_tokens)):
        for end_index in range(start_index + 1, len(non_punct_tokens)):
            span_tokens = non_punct_tokens[start_index : end_index + 1]
            if len(span_tokens) < resolved_config.min_tokens:
                continue
            if not _is_contiguous(span_tokens):
                continue
            if not any(token.pos in resolved_config.content_pos for token in span_tokens):
                continue
            if not _is_dependency_connected(span_tokens):
                continue

            coverage_ratio = len(span_tokens) / len(sentence_token_indices) if sentence_token_indices else 0.0
            if coverage_ratio > resolved_config.max_sentence_coverage_without_full_sentence:
                continue
            if _is_full_sentence_span(span_tokens, sentence_token_indices):
                continue

            char_start, char_end, text = _span_surface(sentence, span_tokens)
            root_token_index = _resolve_span_root_token_index(span_tokens)
            _append_candidate(
                candidates,
                seen_signatures,
                root_token_index=root_token_index,
                token_indices=tuple(token.token_index for token in span_tokens),
                text=text,
                char_start=char_start,
                char_end=char_end,
                coverage_ratio=coverage_ratio,
            )

    for negation_candidate in _build_polish_negation_verb_candidates(
        sentence,
        non_punct_tokens,
        sentence_token_indices=sentence_token_indices,
        config=resolved_config,
    ):
        _append_candidate(
            candidates,
            seen_signatures,
            root_token_index=negation_candidate.root_token_index,
            token_indices=negation_candidate.token_indices,
            text=negation_candidate.text,
            char_start=negation_candidate.char_start,
            char_end=negation_candidate.char_end,
                coverage_ratio=negation_candidate.coverage_ratio,
        )

    for negated_root_candidate in _build_negated_root_single_token_candidates(
        sentence,
        non_punct_tokens,
        sentence_token_indices=sentence_token_indices,
        config=resolved_config,
    ):
        _append_candidate(
            candidates,
            seen_signatures,
            root_token_index=negated_root_candidate.root_token_index,
            token_indices=negated_root_candidate.token_indices,
            text=negated_root_candidate.text,
            char_start=negated_root_candidate.char_start,
            char_end=negated_root_candidate.char_end,
            coverage_ratio=negated_root_candidate.coverage_ratio,
        )

    candidates.sort(key=lambda candidate: (candidate.char_start, candidate.char_end, len(candidate.token_indices)))
    return candidates


def _append_candidate(
    candidates: list[DependencySpanCandidate],
    seen_signatures: set[tuple[int, ...]],
    *,
    root_token_index: int,
    token_indices: tuple[int, ...],
    text: str,
    char_start: int,
    char_end: int,
    coverage_ratio: float,
) -> None:
    if token_indices in seen_signatures:
        return
    seen_signatures.add(token_indices)
    candidates.append(
        DependencySpanCandidate(
            root_token_index=root_token_index,
            token_indices=token_indices,
            text=text,
            char_start=char_start,
            char_end=char_end,
            coverage_ratio=coverage_ratio,
        )
    )


def _is_full_sentence_span(tokens: list[AnalyzedToken], sentence_token_indices: set[int]) -> bool:
    return {token.token_index for token in tokens} == sentence_token_indices


def _span_surface(sentence: AnalyzedSentence, tokens: list[AnalyzedToken]) -> tuple[int, int, str]:
    char_start = min(item.char_start for item in tokens if item.char_start is not None)
    char_end = max(item.char_end for item in tokens if item.char_end is not None)
    if sentence.char_start is not None:
        relative_start = char_start - sentence.char_start
        relative_end = char_end - sentence.char_start
        text = sentence.text[relative_start:relative_end]
    else:
        text = " ".join(item.surface for item in tokens)
    return char_start, char_end, text


def _resolve_span_root_token_index(tokens: list[AnalyzedToken]) -> int:
    token_indices = {token.token_index for token in tokens}
    for token in tokens:
        if token.head_token_index not in token_indices:
            return token.token_index
    return tokens[0].token_index


def _is_dependency_connected(tokens: list[AnalyzedToken]) -> bool:
    token_indices = {token.token_index for token in tokens}
    if len(token_indices) <= 1:
        return True

    adjacency: dict[int, set[int]] = {token.token_index: set() for token in tokens}
    for token in tokens:
        head = token.head_token_index
        if head is not None and head in token_indices:
            adjacency[token.token_index].add(head)
            adjacency[head].add(token.token_index)

    visited: set[int] = set()
    stack = [tokens[0].token_index]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        stack.extend(adjacency[current] - visited)
    return visited == token_indices


def _collect_subtree(token_index: int, children_by_head: dict[int, list[int]]) -> set[int]:
    subtree = {token_index}
    stack = [token_index]
    while stack:
        current = stack.pop()
        for child in children_by_head.get(current, []):
            if child not in subtree:
                subtree.add(child)
                stack.append(child)
    return subtree


def _is_contiguous(tokens: list[AnalyzedToken]) -> bool:
    token_indices = sorted(token.token_index for token in tokens)
    return token_indices == list(range(token_indices[0], token_indices[-1] + 1))


def _build_polish_negation_verb_candidates(
    sentence: AnalyzedSentence,
    tokens: list[AnalyzedToken],
    *,
    sentence_token_indices: set[int],
    config: DependencySpanCandidateConfig,
) -> list[DependencySpanCandidate]:
    candidates: list[DependencySpanCandidate] = []
    if not tokens:
        return candidates

    for index in range(len(tokens) - 1):
        left = tokens[index]
        right = tokens[index + 1]
        if left.surface.casefold() != "nie":
            continue
        if right.pos not in {"VERB", "AUX"}:
            continue
        span_tokens = [left, right]
        if not _is_contiguous(span_tokens):
            continue
        coverage_ratio = len(span_tokens) / len(sentence_token_indices) if sentence_token_indices else 0.0
        if coverage_ratio > config.max_sentence_coverage_without_full_sentence:
            continue
        char_start, char_end, text = _span_surface(sentence, span_tokens)
        candidates.append(
            DependencySpanCandidate(
                root_token_index=right.token_index,
                token_indices=(left.token_index, right.token_index),
                text=text,
                char_start=char_start,
                char_end=char_end,
                coverage_ratio=coverage_ratio,
            )
        )
    return candidates


def _build_negated_root_single_token_candidates(
    sentence: AnalyzedSentence,
    tokens: list[AnalyzedToken],
    *,
    sentence_token_indices: set[int],
    config: DependencySpanCandidateConfig,
) -> list[DependencySpanCandidate]:
    candidates: list[DependencySpanCandidate] = []
    for token in tokens:
        if token.dependency_label != "root":
            continue
        if token.pos not in {"VERB", "AUX"}:
            continue
        if token.polarity != "neg":
            continue
        coverage_ratio = 1 / len(sentence_token_indices) if sentence_token_indices else 0.0
        if coverage_ratio > config.max_sentence_coverage_without_full_sentence:
            continue
        char_start, char_end, text = _span_surface(sentence, [token])
        candidates.append(
            DependencySpanCandidate(
                root_token_index=token.token_index,
                token_indices=(token.token_index,),
                text=text,
                char_start=char_start,
                char_end=char_end,
                coverage_ratio=coverage_ratio,
            )
        )
    return candidates
