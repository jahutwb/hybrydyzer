"""Sentence-level alignment inside an already matched paragraph pair."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, score_paragraph_pair_texts
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.alignment.span_aligner import SpanAlignerConfig, attach_span_alignment_to_sentence_candidate
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, CharacterSpan
from hybrydyzer.models.ingest import Paragraph, Sentence


@dataclass(frozen=True)
class SentenceAlignerConfig:
    paragraph_config: ParagraphAlignerConfig
    grouping_penalty: float = 0.06
    supported_moves: tuple[tuple[int, int], ...] | None = None
    max_dynamic_group_size: int = 3
    span_config: SpanAlignerConfig | None = None


def align_paragraph_sentences(
    source_paragraph: Paragraph,
    target_paragraph: Paragraph,
    embedding_backend: EmbeddingBackend,
    config: SentenceAlignerConfig,
    *,
    source_lang: str = "source",
    target_lang: str = "target",
    profiler: AlignmentProfiler | None = None,
) -> AlignmentArtifact:
    """Build a full-coverage sentence alignment inside one paragraph pair."""

    source_sentences = source_paragraph.sentences
    target_sentences = target_paragraph.sentences
    source_count = len(source_sentences)
    target_count = len(target_sentences)
    supported_moves = _resolve_supported_moves(config, source_count=source_count, target_count=target_count)
    _prepare_sentence_texts(source_sentences, target_sentences, embedding_backend, supported_moves)

    with profiler.stage("sentence_alignment_seconds") if profiler is not None else _nullcontext():
        dp: list[list[float]] = [[inf] * (target_count + 1) for _ in range(source_count + 1)]
        backpointers: dict[tuple[int, int], tuple[int, int]] = {}
        move_scores: dict[tuple[int, int], dict[str, float]] = {}
        dp[0][0] = 0.0

        for i in range(source_count + 1):
            for j in range(target_count + 1):
                if dp[i][j] == inf:
                    continue
                for source_step, target_step in supported_moves:
                    next_i = i + source_step
                    next_j = j + target_step
                    if next_i > source_count or next_j > target_count:
                        continue
                    source_group = source_sentences[i:next_i]
                    target_group = target_sentences[j:next_j]
                    score_components = _score_sentence_group(
                        source_group,
                        target_group,
                        embedding_backend,
                        config,
                    )
                    score = score_components["total_score"]
                    transition_cost = -score + config.grouping_penalty * (source_step + target_step - 2)
                    candidate_cost = dp[i][j] + transition_cost
                    if candidate_cost < dp[next_i][next_j]:
                        dp[next_i][next_j] = candidate_cost
                        backpointers[(next_i, next_j)] = (i, j)
                        move_scores[(next_i, next_j)] = score_components

    candidate_specs: list[tuple[list[Sentence], list[Sentence], dict[str, float], dict[str, str | int | float | bool]]]
    if dp[source_count][target_count] == inf:
        reachable_cursor = _best_reachable_cursor(dp, source_count=source_count, target_count=target_count)
        if reachable_cursor is None:
            score_components = _score_sentence_group(
                source_sentences,
                target_sentences,
                embedding_backend,
                config,
            )
            score_components["fallback_full_block_alignment"] = 1.0
            candidate_specs = [
                (
                    source_sentences,
                    target_sentences,
                    score_components,
                    {"sentence_alignment_mode": "full_block_fallback"},
                )
            ]
        else:
            candidate_specs = _traceback_sentence_candidate_specs(
                reachable_cursor,
                source_sentences,
                target_sentences,
                backpointers,
                move_scores,
            )
            tail_source = source_sentences[reachable_cursor[0] : source_count]
            tail_target = target_sentences[reachable_cursor[1] : target_count]
            tail_score_components = _score_sentence_group(
                tail_source,
                tail_target,
                embedding_backend,
                config,
            )
            tail_score_components["fallback_residual_block_alignment"] = 1.0
            candidate_specs.append(
                (
                    tail_source,
                    tail_target,
                    tail_score_components,
                    {"sentence_alignment_mode": "residual_tail_fallback"},
                )
            )
    else:
        candidate_specs = _traceback_sentence_candidate_specs(
            (source_count, target_count),
            source_sentences,
            target_sentences,
            backpointers,
            move_scores,
        )

    candidates = []
    for candidate_index, (source_group, target_group, score_components, diagnostic_metadata) in enumerate(
        candidate_specs,
        start=1,
    ):
        sentence_candidate = _build_sentence_candidate(
            candidate_id=f"{source_paragraph.id}__{target_paragraph.id}__s-{candidate_index:04d}",
            source_group=source_group,
            target_group=target_group,
            score_components=score_components,
            lexical_scorer=config.paragraph_config.lexical_scorer,
            diagnostic_metadata=diagnostic_metadata,
        )
        if config.span_config is not None:
            attach_span_alignment_to_sentence_candidate(
                sentence_candidate,
                source_group=source_group,
                target_group=target_group,
                embedding_backend=embedding_backend,
                config=config.span_config,
                source_lang=source_lang,
                target_lang=target_lang,
                profiler=profiler,
            )
        candidates.append(sentence_candidate)

    if profiler is not None:
        profiler.increment("sentence_candidate_count", len(candidates))
        profiler.increment(
            "sentence_group_count",
            sum(
                1
                for candidate in candidates
                if len(candidate.source_unit_ids) > 1 or len(candidate.target_unit_ids) > 1
            ),
        )
    return AlignmentArtifact(
        artifact_id=f"{source_paragraph.id}__{target_paragraph.id}__sentence_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="sentence",
        source_parent_unit_id=source_paragraph.id,
        target_parent_unit_id=target_paragraph.id,
        candidates=candidates,
    )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


@dataclass(frozen=True)
class _SentenceGroup:
    sentences: tuple[Sentence, ...]
    text: str


def _best_reachable_cursor(
    dp: list[list[float]],
    *,
    source_count: int,
    target_count: int,
) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_coverage = -1
    best_cost = inf
    for i, row in enumerate(dp):
        for j, cost in enumerate(row):
            if cost == inf or (i == 0 and j == 0):
                continue
            if i >= source_count or j >= target_count:
                continue
            coverage = i + j
            if coverage > best_coverage or (coverage == best_coverage and cost < best_cost):
                best = (i, j)
                best_coverage = coverage
                best_cost = cost
    return best


def _traceback_sentence_candidate_specs(
    cursor: tuple[int, int],
    source_sentences: list[Sentence],
    target_sentences: list[Sentence],
    backpointers: dict[tuple[int, int], tuple[int, int]],
    move_scores: dict[tuple[int, int], dict[str, float]],
) -> list[tuple[list[Sentence], list[Sentence], dict[str, float], dict[str, str | int | float | bool]]]:
    specs: list[tuple[list[Sentence], list[Sentence], dict[str, float], dict[str, str | int | float | bool]]] = []
    while cursor != (0, 0):
        prev_i, prev_j = backpointers[cursor]
        specs.append(
            (
                source_sentences[prev_i : cursor[0]],
                target_sentences[prev_j : cursor[1]],
                move_scores[cursor],
                {},
            )
        )
        cursor = (prev_i, prev_j)
    specs.reverse()
    return specs


def _build_sentence_candidate(
    *,
    candidate_id: str,
    source_group: list[Sentence],
    target_group: list[Sentence],
    score_components: dict[str, float],
    lexical_scorer,
    diagnostic_metadata: dict[str, str | int | float | bool] | None = None,
) -> AlignmentCandidate:
    source_text = " ".join(sentence.text for sentence in source_group)
    target_text = " ".join(sentence.text for sentence in target_group)
    return AlignmentCandidate(
        candidate_id=candidate_id,
        candidate_type="sentence",
        source_unit_ids=[sentence.id for sentence in source_group],
        target_unit_ids=[sentence.id for sentence in target_group],
        source_span=CharacterSpan(
            char_start=source_group[0].char_start,
            char_end=source_group[-1].char_end,
        ),
        target_span=CharacterSpan(
            char_start=target_group[0].char_start,
            char_end=target_group[-1].char_end,
        ),
        alignment_confidence=score_components["total_score"],
        score_components=score_components,
        diagnostic_metadata=diagnostic_metadata or {},
        source_surface_text=source_text,
        target_surface_text=target_text,
        source_lemmas=_lemmatize_text(lexical_scorer, source_text, side="source"),
        target_lemmas=_lemmatize_text(lexical_scorer, target_text, side="target"),
    )


def _score_sentence_group(
    source_group: list[Sentence],
    target_group: list[Sentence],
    embedding_backend: EmbeddingBackend,
    config: SentenceAlignerConfig,
) -> dict[str, float]:
    source_text = " ".join(sentence.text for sentence in source_group)
    target_text = " ".join(sentence.text for sentence in target_group)
    return score_paragraph_pair_texts(
        source_text,
        target_text,
        embedding_backend=embedding_backend,
        config=config.paragraph_config,
    )


def _prepare_sentence_texts(
    source_sentences: list[Sentence],
    target_sentences: list[Sentence],
    embedding_backend: EmbeddingBackend,
    supported_moves: tuple[tuple[int, int], ...],
) -> None:
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if not callable(prepare_texts):
        return

    texts: list[str] = []
    for sentences, max_group in (
        (source_sentences, max(move[0] for move in supported_moves)),
        (target_sentences, max(move[1] for move in supported_moves)),
    ):
        for start in range(len(sentences)):
            for step in range(1, max_group + 1):
                end = start + step
                if end <= len(sentences):
                    texts.append(" ".join(sentence.text for sentence in sentences[start:end]))
    prepare_texts(texts)


def _lemmatize_text(lexical_scorer, text: str, *, side: str) -> list[str]:
    if lexical_scorer is None:
        return []
    lang = lexical_scorer.source_lang if side == "source" else lexical_scorer.target_lang
    seen: set[str] = set()
    ordered: list[str] = []
    for token in lexical_scorer.lemmatizer.lemmatise(lang, text):
        lemma = token.lemma.strip()
        if not lemma:
            continue
        normalized = lemma.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(lemma)
    return ordered


def _resolve_supported_moves(
    config: SentenceAlignerConfig,
    *,
    source_count: int,
    target_count: int,
) -> tuple[tuple[int, int], ...]:
    if config.supported_moves is not None:
        return config.supported_moves
    if source_count <= 0 or target_count <= 0:
        return ((1, 1),)

    smaller = min(source_count, target_count)
    larger = max(source_count, target_count)
    ratio = larger / smaller
    dynamic_group_size = min(config.max_dynamic_group_size, max(1, int(ratio) if ratio.is_integer() else int(ratio) + 1))

    moves: list[tuple[int, int]] = [(1, 1)]
    for step in range(2, dynamic_group_size + 1):
        moves.append((step, 1))
        moves.append((1, step))
    if source_count >= 2 and target_count >= 2:
        moves.append((2, 2))
    return tuple(dict.fromkeys(moves))
