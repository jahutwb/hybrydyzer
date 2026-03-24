"""Lower-level span alignment inside a matched sentence pair."""

from __future__ import annotations

from dataclasses import dataclass

from hybrydyzer.alignment.dependency_span_candidates import (
    DependencySpanCandidateConfig,
    build_dependency_subtree_span_candidates,
)
from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, score_paragraph_pair_texts
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.alignment.span_descent import SpanDescentConfig, decide_span_descent
from hybrydyzer.alignment.token_aligner import (
    TokenAlignerConfig,
    attach_token_alignment_for_token_lists,
    attach_token_alignment_to_span_candidate,
)
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, CharacterSpan
from hybrydyzer.models.ingest import Sentence
from hybrydyzer.text_analysis import TextAnalysisBackend


@dataclass(frozen=True)
class SpanAlignerConfig:
    analysis_backend: TextAnalysisBackend
    paragraph_config: ParagraphAlignerConfig | None = None
    descent_config: SpanDescentConfig = SpanDescentConfig()
    candidate_config: DependencySpanCandidateConfig = DependencySpanCandidateConfig()
    max_candidates: int | None = None
    token_config: TokenAlignerConfig | None = None
    token_descent_min_alignment_confidence: float = 0.8
    token_descent_max_candidates: int = 4
    negation_mismatch_penalty: float = 0.12


def attach_span_alignment_to_sentence_candidate(
    sentence_candidate: AlignmentCandidate,
    *,
    source_group: list[Sentence],
    target_group: list[Sentence],
    embedding_backend: EmbeddingBackend,
    config: SpanAlignerConfig,
    source_lang: str,
    target_lang: str,
    profiler: AlignmentProfiler | None = None,
) -> None:
    decision = decide_span_descent(
        alignment_confidence=sentence_candidate.alignment_confidence,
        score_components=sentence_candidate.score_components,
        config=config.descent_config,
    )
    if not decision.should_descend:
        sentence_candidate.recursion_stop_reason = decision.stop_reason
        return

    if len(source_group) == 1 and len(target_group) == 1:
        sentence_candidate.child_alignment_artifact = align_sentence_spans(
            source_group[0],
            target_group[0],
            embedding_backend=embedding_backend,
            config=config,
            source_lang=source_lang,
            target_lang=target_lang,
            profiler=profiler,
        )
        return

    sentence_candidate.child_alignment_artifact = align_sentence_group_spans(
        source_group,
        target_group,
        embedding_backend=embedding_backend,
        config=config,
        source_lang=source_lang,
        target_lang=target_lang,
        source_parent_unit_id=sentence_candidate.candidate_id,
        target_parent_unit_id=sentence_candidate.candidate_id,
        profiler=profiler,
    )


def align_sentence_spans(
    source_sentence: Sentence,
    target_sentence: Sentence,
    *,
    embedding_backend: EmbeddingBackend,
    config: SpanAlignerConfig,
    source_lang: str,
    target_lang: str,
    profiler: AlignmentProfiler | None = None,
) -> AlignmentArtifact:
    source_analysis = config.analysis_backend.analyze(source_lang, source_sentence.text)
    target_analysis = config.analysis_backend.analyze(target_lang, target_sentence.text)
    source_candidates = build_dependency_subtree_span_candidates(
        source_analysis.sentences[0],
        config=config.candidate_config,
    )
    target_candidates = build_dependency_subtree_span_candidates(
        target_analysis.sentences[0],
        config=config.candidate_config,
    )
    if profiler is not None:
        profiler.increment("span_source_candidate_count", len(source_candidates))
        profiler.increment("span_target_candidate_count", len(target_candidates))
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if callable(prepare_texts):
        prepare_texts([candidate.text for candidate in source_candidates + target_candidates])

    paragraph_config = config.paragraph_config or ParagraphAlignerConfig()
    ranked: list[AlignmentCandidate] = []
    candidate_index = 0
    with profiler.stage("span_alignment_seconds") if profiler is not None else _nullcontext():
        for source_candidate in source_candidates:
            for target_candidate in target_candidates:
                if profiler is not None:
                    profiler.increment("span_pair_scored_count")
                source_span_tokens = _tokens_in_candidate_span(
                    source_analysis.sentences[0],
                    source_candidate.char_start,
                    source_candidate.char_end,
                )
                target_span_tokens = _tokens_in_candidate_span(
                    target_analysis.sentences[0],
                    target_candidate.char_start,
                    target_candidate.char_end,
                )
                score_components = _score_span_pair(
                    source_candidate.text,
                    target_candidate.text,
                    source_tokens=source_span_tokens,
                    target_tokens=target_span_tokens,
                    embedding_backend=embedding_backend,
                    paragraph_config=paragraph_config,
                    negation_mismatch_penalty=config.negation_mismatch_penalty,
                )
                candidate_index += 1
                ranked.append(
                    AlignmentCandidate(
                        candidate_id=f"{source_sentence.id}__{target_sentence.id}__sp-{candidate_index:04d}",
                        candidate_type="span",
                        source_unit_ids=[source_sentence.id],
                        target_unit_ids=[target_sentence.id],
                        source_span=CharacterSpan(
                            char_start=source_sentence.char_start + source_candidate.char_start,
                            char_end=source_sentence.char_start + source_candidate.char_end,
                        ),
                        target_span=CharacterSpan(
                            char_start=target_sentence.char_start + target_candidate.char_start,
                            char_end=target_sentence.char_start + target_candidate.char_end,
                        ),
                        alignment_confidence=score_components["total_score"],
                        score_components=score_components,
                        source_surface_text=source_candidate.text,
                        target_surface_text=target_candidate.text,
                        source_lemmas=_unique_lemmas(
                            token.lemma for token in source_span_tokens
                        ),
                        target_lemmas=_unique_lemmas(
                            token.lemma for token in target_span_tokens
                        ),
                    )
                )

    ranked = _deduplicate_span_candidates(ranked)
    ranked.sort(key=lambda item: item.alignment_confidence, reverse=True)
    if config.token_config is not None:
        claimed_source_token_ids: set[str] = set()
        claimed_target_token_ids: set[str] = set()
        for index, candidate in enumerate(ranked, start=1):
            if index > config.token_descent_max_candidates:
                candidate.recursion_stop_reason = "token_descent_rank_cutoff"
                continue
            if candidate.alignment_confidence < config.token_descent_min_alignment_confidence:
                candidate.recursion_stop_reason = "low_span_alignment_confidence"
                continue
            candidate_source_token_ids = _candidate_token_unit_ids(
                source_analysis.sentences[0],
                candidate.source_span,
                base_id=candidate.source_unit_ids[0],
                base_offset=source_sentence.char_start,
            )
            candidate_target_token_ids = _candidate_token_unit_ids(
                target_analysis.sentences[0],
                candidate.target_span,
                base_id=candidate.target_unit_ids[0],
                base_offset=target_sentence.char_start,
            )
            if (
                claimed_source_token_ids.intersection(candidate_source_token_ids)
                or claimed_target_token_ids.intersection(candidate_target_token_ids)
            ):
                candidate.recursion_stop_reason = "token_overlap_already_claimed"
                continue
            attach_token_alignment_to_span_candidate(
                candidate,
                source_sentence=source_analysis.sentences[0],
                target_sentence=target_analysis.sentences[0],
                embedding_backend=embedding_backend,
                config=config.token_config,
                source_sentence_base_offset=source_sentence.char_start,
                target_sentence_base_offset=target_sentence.char_start,
                source_lang=source_lang,
                target_lang=target_lang,
                profiler=profiler,
            )
            if candidate.child_alignment_artifact is not None:
                for token_candidate in candidate.child_alignment_artifact.candidates:
                    claimed_source_token_ids.update(token_candidate.source_unit_ids)
                    claimed_target_token_ids.update(token_candidate.target_unit_ids)
    final_candidates = ranked if config.max_candidates is None else ranked[: config.max_candidates]
    if profiler is not None:
        profiler.increment("span_candidate_count", len(final_candidates))
    return AlignmentArtifact(
        artifact_id=f"{source_sentence.id}__{target_sentence.id}__span_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="span",
        source_parent_unit_id=source_sentence.id,
        target_parent_unit_id=target_sentence.id,
        candidates=final_candidates,
    )


def align_sentence_group_spans(
    source_group: list[Sentence],
    target_group: list[Sentence],
    *,
    embedding_backend: EmbeddingBackend,
    config: SpanAlignerConfig,
    source_lang: str,
    target_lang: str,
    source_parent_unit_id: str,
    target_parent_unit_id: str,
    profiler: AlignmentProfiler | None = None,
) -> AlignmentArtifact:
    source_block = _compose_sentence_block(
        sentence_id=f"{source_parent_unit_id}__source_block",
        sentences=source_group,
    )
    target_block = _compose_sentence_block(
        sentence_id=f"{target_parent_unit_id}__target_block",
        sentences=target_group,
    )
    source_analysis = config.analysis_backend.analyze(source_lang, source_block.text)
    target_analysis = config.analysis_backend.analyze(target_lang, target_block.text)
    source_candidates = _collect_group_span_candidates(source_analysis, config.candidate_config)
    target_candidates = _collect_group_span_candidates(target_analysis, config.candidate_config)
    if profiler is not None:
        profiler.increment("span_source_candidate_count", len(source_candidates))
        profiler.increment("span_target_candidate_count", len(target_candidates))
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if callable(prepare_texts):
        prepare_texts([candidate.text for candidate, _ in source_candidates + target_candidates])

    paragraph_config = config.paragraph_config or ParagraphAlignerConfig()
    ranked: list[AlignmentCandidate] = []
    candidate_index = 0
    with profiler.stage("span_alignment_seconds") if profiler is not None else _nullcontext():
        for source_candidate, source_sentence in source_candidates:
            for target_candidate, target_sentence in target_candidates:
                if profiler is not None:
                    profiler.increment("span_pair_scored_count")
                source_span_tokens = _tokens_in_candidate_span(
                    source_sentence,
                    source_candidate.char_start,
                    source_candidate.char_end,
                )
                target_span_tokens = _tokens_in_candidate_span(
                    target_sentence,
                    target_candidate.char_start,
                    target_candidate.char_end,
                )
                score_components = _score_span_pair(
                    source_candidate.text,
                    target_candidate.text,
                    source_tokens=source_span_tokens,
                    target_tokens=target_span_tokens,
                    embedding_backend=embedding_backend,
                    paragraph_config=paragraph_config,
                    negation_mismatch_penalty=config.negation_mismatch_penalty,
                )
                candidate_index += 1
                ranked.append(
                    AlignmentCandidate(
                        candidate_id=f"{source_parent_unit_id}__{target_parent_unit_id}__spg-{candidate_index:04d}",
                        candidate_type="span",
                        source_unit_ids=[sentence.id for sentence in source_group],
                        target_unit_ids=[sentence.id for sentence in target_group],
                        source_span=CharacterSpan(
                            char_start=source_block.char_start + source_candidate.char_start,
                            char_end=source_block.char_start + source_candidate.char_end,
                        ),
                        target_span=CharacterSpan(
                            char_start=target_block.char_start + target_candidate.char_start,
                            char_end=target_block.char_start + target_candidate.char_end,
                        ),
                        alignment_confidence=score_components["total_score"],
                        score_components=score_components,
                        source_surface_text=source_candidate.text,
                        target_surface_text=target_candidate.text,
                        source_lemmas=_unique_lemmas(token.lemma for token in source_span_tokens),
                        target_lemmas=_unique_lemmas(token.lemma for token in target_span_tokens),
                    )
                )

    ranked = _deduplicate_span_candidates(ranked)
    ranked.sort(key=lambda item: item.alignment_confidence, reverse=True)
    if config.token_config is not None:
        source_flat_tokens = _flatten_non_punct_tokens(source_analysis)
        target_flat_tokens = _flatten_non_punct_tokens(target_analysis)
        claimed_source_token_ids: set[str] = set()
        claimed_target_token_ids: set[str] = set()
        for index, candidate in enumerate(ranked, start=1):
            if index > config.token_descent_max_candidates:
                candidate.recursion_stop_reason = "token_descent_rank_cutoff"
                continue
            if candidate.alignment_confidence < config.token_descent_min_alignment_confidence:
                candidate.recursion_stop_reason = "low_span_alignment_confidence"
                continue
            candidate_source_tokens = _flat_tokens_in_absolute_span(source_flat_tokens, candidate.source_span)
            candidate_target_tokens = _flat_tokens_in_absolute_span(target_flat_tokens, candidate.target_span)
            candidate_source_token_ids = {
                f"{candidate.source_unit_ids[0]}#tok-{token.sentence_index:04d}-{token.token_index:04d}"
                for token in candidate_source_tokens
            }
            candidate_target_token_ids = {
                f"{candidate.target_unit_ids[0]}#tok-{token.sentence_index:04d}-{token.token_index:04d}"
                for token in candidate_target_tokens
            }
            if (
                claimed_source_token_ids.intersection(candidate_source_token_ids)
                or claimed_target_token_ids.intersection(candidate_target_token_ids)
            ):
                candidate.recursion_stop_reason = "token_overlap_already_claimed"
                continue
            attach_token_alignment_for_token_lists(
                candidate,
                source_tokens=candidate_source_tokens,
                target_tokens=candidate_target_tokens,
                embedding_backend=embedding_backend,
                config=config.token_config,
                source_base_offset=0,
                target_base_offset=0,
                source_lang=source_lang,
                target_lang=target_lang,
                profiler=profiler,
            )
            if candidate.child_alignment_artifact is not None:
                claimed_source_token_ids.update(token.source_unit_ids[0] for token in candidate.child_alignment_artifact.candidates)
                claimed_target_token_ids.update(token.target_unit_ids[0] for token in candidate.child_alignment_artifact.candidates)

    final_candidates = ranked if config.max_candidates is None else ranked[: config.max_candidates]
    if profiler is not None:
        profiler.increment("span_candidate_count", len(final_candidates))
    return AlignmentArtifact(
        artifact_id=f"{source_parent_unit_id}__{target_parent_unit_id}__span_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="span",
        source_parent_unit_id=source_parent_unit_id,
        target_parent_unit_id=target_parent_unit_id,
        candidates=final_candidates,
    )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _deduplicate_span_candidates(candidates: list[AlignmentCandidate]) -> list[AlignmentCandidate]:
    best_by_signature: dict[tuple[int, int, str], AlignmentCandidate] = {}
    for candidate in candidates:
        signature = (
            candidate.target_span.char_start,
            candidate.target_span.char_end,
            candidate.target_surface_text,
        )
        current = best_by_signature.get(signature)
        if current is None or candidate.alignment_confidence > current.alignment_confidence:
            best_by_signature[signature] = candidate
    return list(best_by_signature.values())


def _tokens_in_candidate_span(sentence, char_start: int, char_end: int):
    return [
        token
        for token in sentence.tokens
        if token.char_start is not None
        and token.char_end is not None
        and token.char_start >= char_start
        and token.char_end <= char_end
        and token.pos != "PUNCT"
    ]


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


def _candidate_token_unit_ids(sentence, span: CharacterSpan, *, base_id: str, base_offset: int) -> set[str]:
    token_ids: set[str] = set()
    for token in sentence.tokens:
        if token.pos == "PUNCT" or token.char_start is None or token.char_end is None:
            continue
        absolute_start = base_offset + token.char_start
        absolute_end = base_offset + token.char_end
        if absolute_start >= span.char_start and absolute_end <= span.char_end:
            token_ids.add(f"{base_id}#tok-{token.token_index:04d}")
    return token_ids


def _compose_sentence_block(sentence_id: str, sentences: list[Sentence]) -> Sentence:
    parts: list[str] = []
    cursor = 0
    for index, sentence in enumerate(sentences):
        if index > 0:
            parts.append(" ")
            cursor += 1
        parts.append(sentence.text)
        cursor += len(sentence.text)
    return Sentence(
        id=sentence_id,
        index=1,
        text="".join(parts),
        char_start=sentences[0].char_start,
        char_end=sentences[-1].char_end,
    )


def _collect_group_span_candidates(analysis, candidate_config):
    collected = []
    for sentence in analysis.sentences:
        for candidate in build_dependency_subtree_span_candidates(sentence, config=candidate_config):
            collected.append((candidate, sentence))
    return collected


def _flatten_non_punct_tokens(analysis) -> list[AnalyzedToken]:
    tokens: list[AnalyzedToken] = []
    for sentence in analysis.sentences:
        for token in sentence.tokens:
            if token.pos != "PUNCT":
                tokens.append(token)
    return tokens


def _flat_tokens_in_absolute_span(tokens: list[AnalyzedToken], span: CharacterSpan) -> list[AnalyzedToken]:
    selected: list[AnalyzedToken] = []
    for token in tokens:
        if token.char_start is None or token.char_end is None:
            continue
        if token.char_start >= span.char_start and token.char_end <= span.char_end:
            selected.append(token)
    return selected


def _score_span_pair(
    source_text: str,
    target_text: str,
    *,
    source_tokens: list,
    target_tokens: list,
    embedding_backend: EmbeddingBackend,
    paragraph_config: ParagraphAlignerConfig,
    negation_mismatch_penalty: float = 0.12,
) -> dict[str, float]:
    score_components = score_paragraph_pair_texts(
        source_text,
        target_text,
        embedding_backend=embedding_backend,
        config=paragraph_config,
    )
    negation_signal = _negation_polarity_signal(source_tokens, target_tokens)
    score_components["negation_polarity_match"] = max(negation_signal, 0.0)
    score_components["negation_polarity_conflict"] = max(-negation_signal, 0.0)
    score_components["total_score"] = (
        score_components["total_score"]
        - negation_mismatch_penalty * score_components["negation_polarity_conflict"]
    )
    return score_components


def _negation_polarity_signal(source_tokens: list, target_tokens: list) -> float:
    source_is_neg = any(_is_negation_token(token) for token in source_tokens)
    target_is_neg = any(_is_negation_token(token) for token in target_tokens)
    if source_is_neg and target_is_neg:
        return 1.0
    if source_is_neg != target_is_neg:
        return -1.0
    return 0.0


def _is_negation_token(token) -> bool:
    if getattr(token, "polarity", None) == "neg":
        return True
    return getattr(token, "surface", "").casefold() == "nie"
