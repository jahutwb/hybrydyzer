"""Two-stage paragraph alignment for a pair of already-matched chapters."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import inf
import re

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, CharacterSpan
from hybrydyzer.models.ingest import Chapter, Paragraph


@dataclass(frozen=True)
class ParagraphAlignerConfig:
    grouping_penalty: float = 0.08
    length_weight: float = 0.10
    embedding_weight: float = 0.68
    lexical_weight: float = 0.10
    form_similarity_weight: float = 0.05
    number_weight: float = 0.05
    anchor_weight: float = 0.03
    sentence_count_weight: float = 0.06
    position_prior_weight: float = 0.06
    rare_lemma_weight: float = 0.03
    supported_moves: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1))
    lexical_scorer: LexicalCoverageScorer | None = None
    retrieval_position_band: int | None = None
    min_retrieval_position_band: int = 4
    retrieval_top_k: int = 6
    local_band_padding: int = 4
    relaxed_local_band_padding: int = 10
    anchor_min_score: float = 0.86
    anchor_min_embedding_similarity: float = 0.90
    anchor_min_sentence_count_ratio: float = 0.50
    anchor_min_position_prior: float = 0.45
    repeat_penalty_weight: float = 0.18
    anchor_local_stability_weight: float = 0.08
    repeat_short_max_tokens: int = 6
    repeat_short_max_chars: int = 48


@dataclass(frozen=True)
class _RetrievalCandidate:
    target_index: int
    rank: int
    embedding_similarity: float


@dataclass(frozen=True)
class _AnchorCandidate:
    source_index: int
    target_index: int
    retrieval_rank: int
    anchor_score: float
    score_components: dict[str, float]
    diagnostic_metadata: dict[str, str | int | float | bool]


@dataclass(frozen=True)
class _ChapterAlignmentContext:
    source_count: int
    target_count: int
    source_rare_lemmas: list[set[str]]
    target_rare_lemmas: list[set[str]]
    source_repeat_counts: list[int]
    target_repeat_counts: list[int]


def align_chapter_paragraphs(
    source_chapter: Chapter,
    target_chapter: Chapter,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    source_lang: str = "source",
    target_lang: str = "target",
    profiler: AlignmentProfiler | None = None,
) -> AlignmentArtifact:
    """Align paragraphs inside a pair of already-matched chapters."""

    source_paragraphs = source_chapter.paragraphs
    target_paragraphs = target_chapter.paragraphs
    _prepare_group_texts(source_paragraphs, target_paragraphs, embedding_backend, config.supported_moves)
    chapter_context = _build_chapter_alignment_context(source_paragraphs, target_paragraphs, config)
    score_cache: dict[tuple[int, int, int, int], dict[str, float]] = {}

    with profiler.stage("paragraph_alignment_seconds") if profiler is not None else _nullcontext():
        retrieval = _build_retrieval_candidates(
            source_paragraphs,
            target_paragraphs,
            embedding_backend,
            config,
        )
        anchors = _select_anchor_candidates(
            source_paragraphs,
            target_paragraphs,
            embedding_backend,
            config,
            retrieval=retrieval,
            chapter_context=chapter_context,
            score_cache=score_cache,
        )
        candidates = _align_between_anchors(
            source_chapter=source_chapter,
            target_chapter=target_chapter,
            source_paragraphs=source_paragraphs,
            target_paragraphs=target_paragraphs,
            embedding_backend=embedding_backend,
            config=config,
            retrieval=retrieval,
            anchors=anchors,
            chapter_context=chapter_context,
            score_cache=score_cache,
        )

    if profiler is not None:
        profiler.increment("paragraph_candidate_count", len(candidates))
    return AlignmentArtifact(
        artifact_id=f"{source_chapter.id}__{target_chapter.id}__paragraph_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="paragraph",
        source_parent_unit_id=source_chapter.id,
        target_parent_unit_id=target_chapter.id,
        candidates=candidates,
    )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _align_between_anchors(
    *,
    source_chapter: Chapter,
    target_chapter: Chapter,
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    retrieval: dict[int, list[_RetrievalCandidate]],
    anchors: list[_AnchorCandidate],
    chapter_context: _ChapterAlignmentContext,
    score_cache: dict[tuple[int, int, int, int], dict[str, float]],
) -> list[AlignmentCandidate]:
    candidates: list[AlignmentCandidate] = []
    candidate_index = 0
    previous_source = -1
    previous_target = -1

    for anchor in anchors:
        segment_candidates = _align_local_segment(
            source_chapter=source_chapter,
            target_chapter=target_chapter,
            source_paragraphs=source_paragraphs,
            target_paragraphs=target_paragraphs,
            source_start=previous_source + 1,
            source_end=anchor.source_index,
            target_start=previous_target + 1,
            target_end=anchor.target_index,
            embedding_backend=embedding_backend,
            config=config,
            retrieval=retrieval,
            chapter_context=chapter_context,
            candidate_index_start=candidate_index,
            score_cache=score_cache,
        )
        candidates.extend(segment_candidates)
        candidate_index += len(segment_candidates)

        candidate_index += 1
        anchor_score_components = dict(anchor.score_components)
        anchor_score_components["anchor_selected"] = 1.0
        anchor_score_components["anchor_score"] = anchor.anchor_score
        anchor_score_components["retrieval_rank"] = float(anchor.retrieval_rank)
        candidates.append(
            _build_candidate(
                source_chapter=source_chapter,
                target_chapter=target_chapter,
                candidate_index=candidate_index,
                source_group=[source_paragraphs[anchor.source_index]],
                target_group=[target_paragraphs[anchor.target_index]],
                score_components=anchor_score_components,
                lexical_scorer=config.lexical_scorer,
                diagnostic_metadata=anchor.diagnostic_metadata,
            )
        )
        previous_source = anchor.source_index
        previous_target = anchor.target_index

    tail_candidates = _align_local_segment(
        source_chapter=source_chapter,
        target_chapter=target_chapter,
        source_paragraphs=source_paragraphs,
        target_paragraphs=target_paragraphs,
        source_start=previous_source + 1,
        source_end=len(source_paragraphs),
        target_start=previous_target + 1,
        target_end=len(target_paragraphs),
        embedding_backend=embedding_backend,
        config=config,
        retrieval=retrieval,
        chapter_context=chapter_context,
        candidate_index_start=candidate_index,
        score_cache=score_cache,
    )
    candidates.extend(tail_candidates)
    return candidates


def _align_local_segment(
    *,
    source_chapter: Chapter,
    target_chapter: Chapter,
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    source_start: int,
    source_end: int,
    target_start: int,
    target_end: int,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    retrieval: dict[int, list[_RetrievalCandidate]],
    chapter_context: _ChapterAlignmentContext,
    candidate_index_start: int,
    score_cache: dict[tuple[int, int, int, int], dict[str, float]],
) -> list[AlignmentCandidate]:
    return _align_local_segment_with_padding(
        source_chapter=source_chapter,
        target_chapter=target_chapter,
        source_paragraphs=source_paragraphs,
        target_paragraphs=target_paragraphs,
        source_start=source_start,
        source_end=source_end,
        target_start=target_start,
        target_end=target_end,
        embedding_backend=embedding_backend,
        config=config,
        retrieval=retrieval,
        chapter_context=chapter_context,
        candidate_index_start=candidate_index_start,
        score_cache=score_cache,
        band_padding=config.local_band_padding,
    )


def _align_local_segment_with_padding(
    *,
    source_chapter: Chapter,
    target_chapter: Chapter,
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    source_start: int,
    source_end: int,
    target_start: int,
    target_end: int,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    retrieval: dict[int, list[_RetrievalCandidate]],
    chapter_context: _ChapterAlignmentContext,
    candidate_index_start: int,
    score_cache: dict[tuple[int, int, int, int], dict[str, float]],
    band_padding: int,
) -> list[AlignmentCandidate]:
    source_count = source_end - source_start
    target_count = target_end - target_start
    if source_count == 0 and target_count == 0:
        return []
    if source_count == 0 or target_count == 0:
        return []

    dp: list[list[float]] = [[inf] * (target_count + 1) for _ in range(source_count + 1)]
    backpointers: dict[tuple[int, int], tuple[int, int]] = {}
    move_scores: dict[tuple[int, int], dict[str, float]] = {}
    dp[0][0] = 0.0

    for local_i in range(source_count + 1):
        for local_j in range(target_count + 1):
            if dp[local_i][local_j] == inf:
                continue
            for source_step, target_step in config.supported_moves:
                next_i = local_i + source_step
                next_j = local_j + target_step
                if next_i > source_count or next_j > target_count:
                    continue
                global_source_start = source_start + local_i
                global_source_end = source_start + next_i
                global_target_start = target_start + local_j
                global_target_end = target_start + next_j
                if not _group_matches_retrieval_band(
                    global_source_start,
                    global_source_end,
                    global_target_start,
                    global_target_end,
                    retrieval=retrieval,
                    config=config,
                    band_padding=band_padding,
                ):
                    continue
                source_group = source_paragraphs[global_source_start:global_source_end]
                target_group = target_paragraphs[global_target_start:global_target_end]
                score_components = _score_group(
                    source_group,
                    target_group,
                    embedding_backend,
                    config,
                    source_start_index=global_source_start,
                    target_start_index=global_target_start,
                    chapter_context=chapter_context,
                    score_cache=score_cache,
                )
                score_components["anchor_selected"] = 0.0
                score_components["anchor_score"] = 0.0
                score_components["retrieval_rank"] = float(
                    _best_retrieval_rank(global_source_start, global_source_end, global_target_start, global_target_end, retrieval)
                )
                score = score_components["total_score"]
                transition_cost = -score + config.grouping_penalty * (source_step + target_step - 2)
                candidate_cost = dp[local_i][local_j] + transition_cost
                if candidate_cost < dp[next_i][next_j]:
                    dp[next_i][next_j] = candidate_cost
                    backpointers[(next_i, next_j)] = (local_i, local_j)
                    move_scores[(next_i, next_j)] = score_components

    if dp[source_count][target_count] == inf:
        if band_padding < config.relaxed_local_band_padding:
            return _align_local_segment_with_padding(
                source_chapter=source_chapter,
                target_chapter=target_chapter,
                source_paragraphs=source_paragraphs,
                target_paragraphs=target_paragraphs,
                source_start=source_start,
                source_end=source_end,
                target_start=target_start,
                target_end=target_end,
                embedding_backend=embedding_backend,
                config=config,
                retrieval=retrieval,
                chapter_context=chapter_context,
                candidate_index_start=candidate_index_start,
                score_cache=score_cache,
                band_padding=config.relaxed_local_band_padding,
            )
        msg = (
            f"Could not align local paragraph band {source_chapter.id}:{source_start}-{source_end} "
            f"-> {target_chapter.id}:{target_start}-{target_end}"
        )
        raise ValueError(msg)

    candidates: list[AlignmentCandidate] = []
    cursor = (source_count, target_count)
    candidate_index = candidate_index_start
    while cursor != (0, 0):
        prev_i, prev_j = backpointers[cursor]
        global_source_start = source_start + prev_i
        global_source_end = source_start + cursor[0]
        global_target_start = target_start + prev_j
        global_target_end = target_start + cursor[1]
        source_group = source_paragraphs[global_source_start:global_source_end]
        target_group = target_paragraphs[global_target_start:global_target_end]
        candidate_index += 1
        candidates.append(
            _build_candidate(
                source_chapter=source_chapter,
                target_chapter=target_chapter,
                candidate_index=candidate_index,
                source_group=source_group,
                target_group=target_group,
                score_components=move_scores[cursor],
                lexical_scorer=config.lexical_scorer,
                diagnostic_metadata=_local_candidate_diagnostics(
                    source_group=source_group,
                    target_group=target_group,
                    score_components=move_scores[cursor],
                    config=config,
                ),
            )
        )
        cursor = (prev_i, prev_j)

    candidates.reverse()
    return candidates


def _build_retrieval_candidates(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
) -> dict[int, list[_RetrievalCandidate]]:
    retrieval: dict[int, list[_RetrievalCandidate]] = {}
    source_count = len(source_paragraphs)
    target_count = len(target_paragraphs)
    retrieval_band = _effective_retrieval_position_band(source_count, target_count, config)
    for source_index, source_paragraph in enumerate(source_paragraphs):
        expected_target = _expected_target_index(source_index, source_count, target_count)
        left = max(0, expected_target - retrieval_band)
        right = min(target_count - 1, expected_target + retrieval_band)
        ranked = sorted(
            (
                (
                    target_index,
                    embedding_backend.similarity(source_paragraph.text, target_paragraphs[target_index].text),
                )
                for target_index in range(left, right + 1)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        retrieval[source_index] = [
            _RetrievalCandidate(
                target_index=target_index,
                rank=rank,
                embedding_similarity=embedding_similarity,
            )
            for rank, (target_index, embedding_similarity) in enumerate(
                ranked[: config.retrieval_top_k],
                start=1,
            )
        ]
    return retrieval


def _effective_retrieval_position_band(source_count: int, target_count: int, config: ParagraphAlignerConfig) -> int:
    if config.retrieval_position_band is not None:
        return max(0, config.retrieval_position_band)
    return max(config.min_retrieval_position_band, abs(source_count - target_count))


def _select_anchor_candidates(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    *,
    retrieval: dict[int, list[_RetrievalCandidate]],
    chapter_context: _ChapterAlignmentContext,
    score_cache: dict[tuple[int, int, int, int], dict[str, float]],
) -> list[_AnchorCandidate]:
    best_by_source: dict[int, _AnchorCandidate] = {}
    best_by_target: dict[int, _AnchorCandidate] = {}

    for source_index, retrieval_candidates in retrieval.items():
        for retrieval_candidate in retrieval_candidates:
            target_index = retrieval_candidate.target_index
            score_components = _score_group(
                [source_paragraphs[source_index]],
                [target_paragraphs[target_index]],
                embedding_backend,
                config,
                source_start_index=source_index,
                target_start_index=target_index,
                chapter_context=chapter_context,
                score_cache=score_cache,
            )
            anchor_score = _anchor_score(score_components)
            local_anchor_stability = _local_anchor_stability(
                source_paragraphs,
                target_paragraphs,
                embedding_backend,
                config,
                source_index=source_index,
                target_index=target_index,
                chapter_context=chapter_context,
                score_cache=score_cache,
            )
            repeat_penalty = _repeat_penalty(
                score_components["repeat_count_source"],
                score_components["repeat_count_target"],
                config,
            )
            score_components["repeat_penalty"] = repeat_penalty
            score_components["local_anchor_stability"] = local_anchor_stability
            anchor_score = max(0.0, anchor_score + config.anchor_local_stability_weight * local_anchor_stability - repeat_penalty)
            reject_reason = _anchor_rejected_reason(
                source_paragraph=source_paragraphs[source_index],
                target_paragraph=target_paragraphs[target_index],
                score_components=score_components,
                config=config,
            )
            if (
                anchor_score < config.anchor_min_score
                or score_components["embedding_similarity"] < config.anchor_min_embedding_similarity
                or score_components["sentence_count_ratio"] < config.anchor_min_sentence_count_ratio
                or score_components["position_prior"] < config.anchor_min_position_prior
                or reject_reason is not None
            ):
                continue
            anchor = _AnchorCandidate(
                source_index=source_index,
                target_index=target_index,
                retrieval_rank=retrieval_candidate.rank,
                anchor_score=anchor_score,
                score_components=score_components,
                diagnostic_metadata={
                    "anchor_selected_reason": "mutual_best_stable_anchor",
                    "anchor_rejected_reason": "",
                },
            )
            current_source = best_by_source.get(source_index)
            if current_source is None or _anchor_priority(anchor) > _anchor_priority(current_source):
                best_by_source[source_index] = anchor
            current_target = best_by_target.get(target_index)
            if current_target is None or _anchor_priority(anchor) > _anchor_priority(current_target):
                best_by_target[target_index] = anchor

    mutual = [
        anchor
        for source_index, anchor in best_by_source.items()
        if best_by_target.get(anchor.target_index) == anchor and best_by_source.get(source_index) == anchor
    ]
    mutual.sort(key=lambda item: (item.source_index, item.target_index))

    selected: list[_AnchorCandidate] = []
    previous_source = -1
    previous_target = -1
    for anchor in mutual:
        if anchor.source_index <= previous_source or anchor.target_index <= previous_target:
            continue
        gap_source = anchor.source_index - previous_source - 1
        gap_target = anchor.target_index - previous_target - 1
        if (gap_source == 0) != (gap_target == 0):
            continue
        selected.append(anchor)
        previous_source = anchor.source_index
        previous_target = anchor.target_index
    return selected


def _anchor_score(score_components: dict[str, float]) -> float:
    return (
        0.42 * score_components["embedding_similarity"]
        + 0.14 * score_components["length_ratio_chars"]
        + 0.12 * score_components["sentence_count_ratio"]
        + 0.12 * score_components["position_prior"]
        + 0.07 * score_components["number_overlap"]
        + 0.07 * score_components["anchor_overlap"]
        + 0.06 * score_components["lexical_coverage_bidirectional"]
    )


def _anchor_priority(anchor: _AnchorCandidate) -> tuple[float, float, float, float, float]:
    return (
        anchor.anchor_score,
        -anchor.score_components["positional_error"],
        anchor.score_components.get("local_anchor_stability", 0.0),
        -float(anchor.retrieval_rank),
        -float(anchor.target_index),
    )


def _group_matches_retrieval_band(
    source_start: int,
    source_end: int,
    target_start: int,
    target_end: int,
    *,
    retrieval: dict[int, list[_RetrievalCandidate]],
    config: ParagraphAlignerConfig,
    band_padding: int | None = None,
) -> bool:
    effective_padding = config.local_band_padding if band_padding is None else band_padding
    allowed_targets: set[int] = set()
    for source_index in range(source_start, source_end):
        for retrieval_candidate in retrieval.get(source_index, []):
            left = max(0, retrieval_candidate.target_index - effective_padding)
            right = retrieval_candidate.target_index + effective_padding
            allowed_targets.update(range(left, right + 1))
    if not allowed_targets:
        return False
    return any(target_index in allowed_targets for target_index in range(target_start, target_end))


def _best_retrieval_rank(
    source_start: int,
    source_end: int,
    target_start: int,
    target_end: int,
    retrieval: dict[int, list[_RetrievalCandidate]],
) -> int:
    best_rank = 0
    for source_index in range(source_start, source_end):
        for retrieval_candidate in retrieval.get(source_index, []):
            if target_start <= retrieval_candidate.target_index < target_end:
                if best_rank == 0 or retrieval_candidate.rank < best_rank:
                    best_rank = retrieval_candidate.rank
    return best_rank


def _build_candidate(
    *,
    source_chapter: Chapter,
    target_chapter: Chapter,
    candidate_index: int,
    source_group: list[Paragraph],
    target_group: list[Paragraph],
    score_components: dict[str, float],
    lexical_scorer: LexicalCoverageScorer | None,
    diagnostic_metadata: dict[str, str | int | float | bool] | None = None,
) -> AlignmentCandidate:
    source_text = "\n\n".join(paragraph.text for paragraph in source_group)
    target_text = "\n\n".join(paragraph.text for paragraph in target_group)
    return AlignmentCandidate(
        candidate_id=f"{source_chapter.id}__{target_chapter.id}__c-{candidate_index:04d}",
        candidate_type="paragraph",
        source_unit_ids=[paragraph.id for paragraph in source_group],
        target_unit_ids=[paragraph.id for paragraph in target_group],
        source_span=_character_span(source_group),
        target_span=_character_span(target_group),
        alignment_confidence=score_components["total_score"],
        score_components=score_components,
        diagnostic_metadata=diagnostic_metadata or {},
        source_surface_text=source_text,
        target_surface_text=target_text,
        source_lemmas=_lemmatize_text(lexical_scorer, source_text, side="source"),
        target_lemmas=_lemmatize_text(lexical_scorer, target_text, side="target"),
    )


def _score_group(
    source_group: list[Paragraph],
    target_group: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    *,
    source_start_index: int,
    target_start_index: int,
    chapter_context: _ChapterAlignmentContext,
    score_cache: dict[tuple[int, int, int, int], dict[str, float]],
) -> dict[str, float]:
    cache_key = (
        source_start_index,
        source_start_index + len(source_group),
        target_start_index,
        target_start_index + len(target_group),
    )
    cached = score_cache.get(cache_key)
    if cached is not None:
        return dict(cached)
    source_text = "\n\n".join(paragraph.text for paragraph in source_group)
    target_text = "\n\n".join(paragraph.text for paragraph in target_group)
    source_sentence_count = sum(len(paragraph.sentences) for paragraph in source_group)
    target_sentence_count = sum(len(paragraph.sentences) for paragraph in target_group)
    score_components = score_paragraph_pair_texts(
        source_text=source_text,
        target_text=target_text,
        source_sentence_count=source_sentence_count,
        target_sentence_count=target_sentence_count,
        source_relative_position=_relative_group_position(
            source_start_index,
            len(source_group),
            chapter_context.source_count,
        ),
        target_relative_position=_relative_group_position(
            target_start_index,
            len(target_group),
            chapter_context.target_count,
        ),
        rare_lemma_overlap=_rare_lemma_overlap(
            source_group,
            target_group,
            config.lexical_scorer,
            chapter_context,
        ),
        embedding_backend=embedding_backend,
        config=config,
    )
    score_components["repeat_count_source"] = float(_group_repeat_count(source_group, chapter_context, side="source"))
    score_components["repeat_count_target"] = float(_group_repeat_count(target_group, chapter_context, side="target"))
    score_components["repeat_penalty"] = _repeat_penalty(
        score_components["repeat_count_source"],
        score_components["repeat_count_target"],
        config,
    )
    score_components["positional_error"] = abs(
        score_components["position_prior"] - 1.0
    )
    score_components["local_anchor_stability"] = 0.0
    score_cache[cache_key] = dict(score_components)
    return score_components


def score_paragraph_pair_texts(
    source_text: str,
    target_text: str,
    *,
    source_sentence_count: int | None = None,
    target_sentence_count: int | None = None,
    source_relative_position: float | None = None,
    target_relative_position: float | None = None,
    rare_lemma_overlap: float = 0.0,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
) -> dict[str, float]:
    embedding_similarity = embedding_backend.similarity(source_text, target_text)
    source_length = len(source_text)
    target_length = len(target_text)
    length_ratio_chars = min(source_length, target_length) / max(source_length, target_length)
    lexical_result = _score_lexical_coverage(source_text, target_text, config.lexical_scorer)
    lexical_coverage_bidirectional = lexical_result["lexical_coverage_bidirectional"]
    form_similarity_bidirectional = lexical_result["form_similarity_bidirectional"]
    number_overlap = _number_overlap(source_text, target_text)
    named_entity_overlap = _anchor_overlap(source_text, target_text)
    sentence_count_ratio = _sentence_count_ratio(source_sentence_count, target_sentence_count)
    position_prior = _position_prior(source_relative_position, target_relative_position)
    total_score = (
        config.embedding_weight * embedding_similarity
        + config.length_weight * length_ratio_chars
        + config.lexical_weight * lexical_coverage_bidirectional
        + config.form_similarity_weight * form_similarity_bidirectional
        + config.number_weight * number_overlap
        + config.anchor_weight * named_entity_overlap
        + config.sentence_count_weight * sentence_count_ratio
        + config.position_prior_weight * position_prior
        + config.rare_lemma_weight * rare_lemma_overlap
    )
    return {
        "embedding_similarity": embedding_similarity,
        "length_ratio_chars": length_ratio_chars,
        "sentence_count_ratio": sentence_count_ratio,
        "position_prior": position_prior,
        "lexical_coverage_bidirectional": lexical_coverage_bidirectional,
        "lexical_coverage_source2target": lexical_result["lexical_coverage_source2target"],
        "lexical_coverage_target2source": lexical_result["lexical_coverage_target2source"],
        "form_similarity_bidirectional": form_similarity_bidirectional,
        "form_similarity_source2target": lexical_result["form_similarity_source2target"],
        "form_similarity_target2source": lexical_result["form_similarity_target2source"],
        "number_overlap": number_overlap,
        "named_entity_overlap": named_entity_overlap,
        "anchor_overlap": named_entity_overlap,
        "rare_lemma_overlap": rare_lemma_overlap,
        "total_score": total_score,
    }


def _character_span(paragraphs: list[Paragraph]) -> CharacterSpan:
    return CharacterSpan(
        char_start=paragraphs[0].char_start,
        char_end=paragraphs[-1].char_end,
    )


def _prepare_group_texts(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    supported_moves: tuple[tuple[int, int], ...],
) -> None:
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if not callable(prepare_texts):
        return

    texts: list[str] = []
    for paragraphs, max_group in (
        (source_paragraphs, max(move[0] for move in supported_moves)),
        (target_paragraphs, max(move[1] for move in supported_moves)),
    ):
        for start in range(len(paragraphs)):
            for step in range(1, max_group + 1):
                end = start + step
                if end <= len(paragraphs):
                    texts.append("\n\n".join(paragraph.text for paragraph in paragraphs[start:end]))
    prepare_texts(texts)


def _build_chapter_alignment_context(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    config: ParagraphAlignerConfig,
) -> _ChapterAlignmentContext:
    return _ChapterAlignmentContext(
        source_count=len(source_paragraphs),
        target_count=len(target_paragraphs),
        source_rare_lemmas=_rare_lemmas_by_paragraph(source_paragraphs, config.lexical_scorer, side="source"),
        target_rare_lemmas=_rare_lemmas_by_paragraph(target_paragraphs, config.lexical_scorer, side="target"),
        source_repeat_counts=_repeat_counts_by_paragraph(source_paragraphs),
        target_repeat_counts=_repeat_counts_by_paragraph(target_paragraphs),
    )


def _repeat_counts_by_paragraph(paragraphs: list[Paragraph]) -> list[int]:
    fingerprints = [_paragraph_fingerprint(paragraph.text) for paragraph in paragraphs]
    frequencies = Counter(fingerprints)
    return [frequencies[fingerprint] for fingerprint in fingerprints]


def _paragraph_fingerprint(text: str) -> str:
    normalized = re.sub(r"[^\w\s]", " ", text.casefold())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _group_repeat_count(
    paragraphs: list[Paragraph],
    chapter_context: _ChapterAlignmentContext,
    *,
    side: str,
) -> int:
    counts = chapter_context.source_repeat_counts if side == "source" else chapter_context.target_repeat_counts
    return max((counts[paragraph.index - 1] for paragraph in paragraphs), default=1)


def _repeat_penalty(repeat_count_source: float, repeat_count_target: float, config: ParagraphAlignerConfig) -> float:
    repeat_excess = max(0.0, repeat_count_source - 1.0) + max(0.0, repeat_count_target - 1.0)
    return min(config.repeat_penalty_weight, 0.06 * repeat_excess)


def _is_short_repeat_paragraph(paragraph: Paragraph, repeat_count: float, config: ParagraphAlignerConfig) -> bool:
    token_count = len(re.findall(r"\w+", paragraph.text))
    return repeat_count > 1.0 and (
        token_count <= config.repeat_short_max_tokens or len(paragraph.text) <= config.repeat_short_max_chars
    )


def _anchor_rejected_reason(
    *,
    source_paragraph: Paragraph,
    target_paragraph: Paragraph,
    score_components: dict[str, float],
    config: ParagraphAlignerConfig,
) -> str | None:
    if _is_short_repeat_paragraph(source_paragraph, score_components["repeat_count_source"], config) or _is_short_repeat_paragraph(
        target_paragraph,
        score_components["repeat_count_target"],
        config,
    ):
        return "repeat_short_paragraph"
    return None


def _local_anchor_stability(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    *,
    source_index: int,
    target_index: int,
    chapter_context: _ChapterAlignmentContext,
    score_cache: dict[tuple[int, int, int, int], dict[str, float]],
) -> float:
    neighbor_scores: list[float] = []
    for source_neighbor, target_neighbor in (
        (source_index - 1, target_index - 1),
        (source_index + 1, target_index + 1),
    ):
        if not (0 <= source_neighbor < len(source_paragraphs) and 0 <= target_neighbor < len(target_paragraphs)):
            continue
        neighbor_score = _score_group(
            [source_paragraphs[source_neighbor]],
            [target_paragraphs[target_neighbor]],
            embedding_backend,
            config,
            source_start_index=source_neighbor,
            target_start_index=target_neighbor,
            chapter_context=chapter_context,
            score_cache=score_cache,
        )
        neighbor_scores.append(neighbor_score["total_score"])
    if not neighbor_scores:
        return 0.0
    return sum(neighbor_scores) / len(neighbor_scores)


def _local_candidate_diagnostics(
    *,
    source_group: list[Paragraph],
    target_group: list[Paragraph],
    score_components: dict[str, float],
    config: ParagraphAlignerConfig,
) -> dict[str, str | int | float | bool]:
    if len(source_group) == 1 and len(target_group) == 1:
        if _is_short_repeat_paragraph(source_group[0], score_components["repeat_count_source"], config) or _is_short_repeat_paragraph(
            target_group[0],
            score_components["repeat_count_target"],
            config,
        ):
            rejected_reason = "repeat_short_paragraph"
        else:
            rejected_reason = "not_selected_as_anchor"
    else:
        rejected_reason = "aligned_by_local_dp_group"
    return {
        "anchor_selected_reason": "",
        "anchor_rejected_reason": rejected_reason,
    }


def _rare_lemmas_by_paragraph(
    paragraphs: list[Paragraph],
    lexical_scorer: LexicalCoverageScorer | None,
    *,
    side: str,
) -> list[set[str]]:
    if lexical_scorer is None:
        return [set() for _ in paragraphs]
    lemma_lists = [
        set(_lemmatize_text(lexical_scorer, paragraph.text, side=side))
        for paragraph in paragraphs
    ]
    frequencies = Counter(lemma.casefold() for lemmas in lemma_lists for lemma in lemmas)
    return [
        {lemma for lemma in lemmas if frequencies[lemma.casefold()] == 1}
        for lemmas in lemma_lists
    ]


def _rare_lemma_overlap(
    source_group: list[Paragraph],
    target_group: list[Paragraph],
    lexical_scorer: LexicalCoverageScorer | None,
    chapter_context: _ChapterAlignmentContext,
) -> float:
    if lexical_scorer is None:
        return 0.0
    source_indices = [paragraph.index - 1 for paragraph in source_group]
    target_indices = [paragraph.index - 1 for paragraph in target_group]
    source_rare = {lemma for index in source_indices for lemma in chapter_context.source_rare_lemmas[index]}
    target_rare = {lemma for index in target_indices for lemma in chapter_context.target_rare_lemmas[index]}
    if not source_rare or not target_rare:
        return 0.0
    rare_score = lexical_scorer.score(" ".join(sorted(source_rare)), " ".join(sorted(target_rare)))
    return rare_score.bidirectional_coverage


def _relative_group_position(start_index: int, group_size: int, total_count: int) -> float:
    if total_count <= 1:
        return 0.0
    center_index = start_index + (group_size - 1) / 2
    return center_index / (total_count - 1)


def _sentence_count_ratio(source_count: int | None, target_count: int | None) -> float:
    if source_count is None or target_count is None:
        return 0.0
    if source_count <= 0 or target_count <= 0:
        return 0.0
    return min(source_count, target_count) / max(source_count, target_count)


def _position_prior(source_relative_position: float | None, target_relative_position: float | None) -> float:
    if source_relative_position is None or target_relative_position is None:
        return 0.0
    return max(0.0, 1.0 - abs(source_relative_position - target_relative_position))


def _expected_target_index(source_index: int, source_count: int, target_count: int) -> int:
    if source_count <= 1 or target_count <= 1:
        return 0
    return round(source_index * (target_count - 1) / (source_count - 1))


def _tokenize_for_overlap(text: str) -> set[str]:
    return {token for token in re.findall(r"\w+", text.lower()) if len(token) >= 2}


def _lexical_coverage_bidirectional(source_text: str, target_text: str) -> float:
    source_tokens = _tokenize_for_overlap(source_text)
    target_tokens = _tokenize_for_overlap(target_text)
    if not source_tokens or not target_tokens:
        return 0.0
    overlap = len(source_tokens & target_tokens)
    source_coverage = overlap / len(source_tokens)
    target_coverage = overlap / len(target_tokens)
    return (source_coverage + target_coverage) / 2


def _score_lexical_coverage(
    source_text: str,
    target_text: str,
    lexical_scorer: LexicalCoverageScorer | None,
) -> dict[str, float]:
    if lexical_scorer is not None:
        result = lexical_scorer.score(source_text, target_text)
        return {
            "lexical_coverage_source2target": result.source_to_target_coverage,
            "lexical_coverage_target2source": result.target_to_source_coverage,
            "lexical_coverage_bidirectional": result.bidirectional_coverage,
            "form_similarity_source2target": result.form_similarity_source2target,
            "form_similarity_target2source": result.form_similarity_target2source,
            "form_similarity_bidirectional": result.form_similarity_bidirectional,
        }

    coverage = _lexical_coverage_bidirectional(source_text, target_text)
    return {
        "lexical_coverage_source2target": coverage,
        "lexical_coverage_target2source": coverage,
        "lexical_coverage_bidirectional": coverage,
        "form_similarity_source2target": 0.0,
        "form_similarity_target2source": 0.0,
        "form_similarity_bidirectional": 0.0,
    }


def _number_overlap(source_text: str, target_text: str) -> float:
    source_numbers = set(re.findall(r"\d+", source_text))
    target_numbers = set(re.findall(r"\d+", target_text))
    if not source_numbers and not target_numbers:
        return 0.0
    union = source_numbers | target_numbers
    if not union:
        return 0.0
    return len(source_numbers & target_numbers) / len(union)


def _anchor_overlap(source_text: str, target_text: str) -> float:
    source_anchors = {token for token in re.findall(r"\b[\w-]*[A-ZĄĆĘŁŃÓŚŹŻ][\w-]*\b", source_text)}
    target_anchors = {token for token in re.findall(r"\b[\w-]*[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][\w-]*\b", target_text)}
    if not source_anchors and not target_anchors:
        return 0.0
    union = source_anchors | target_anchors
    if not union:
        return 0.0
    return len(source_anchors & target_anchors) / len(union)


def _lemmatize_text(
    lexical_scorer: LexicalCoverageScorer | None,
    text: str,
    *,
    side: str,
) -> list[str]:
    if lexical_scorer is None:
        return []
    lang = lexical_scorer.source_lang if side == "source" else lexical_scorer.target_lang
    return _unique_lemmas(token.lemma for token in lexical_scorer.lemmatizer.lemmatise(lang, text))


def _unique_lemmas(lemmas) -> list[str]:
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
