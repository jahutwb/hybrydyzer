"""Lower-level span alignment inside a matched sentence pair."""

from __future__ import annotations

from dataclasses import dataclass

from hybrydyzer.alignment.dependency_span_candidates import (
    DependencySpanCandidateConfig,
    build_dependency_subtree_span_candidates,
)
from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, score_paragraph_pair_texts
from hybrydyzer.alignment.span_descent import SpanDescentConfig, decide_span_descent
from hybrydyzer.alignment.token_aligner import TokenAlignerConfig, attach_token_alignment_to_span_candidate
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


def attach_span_alignment_to_sentence_candidate(
    sentence_candidate: AlignmentCandidate,
    *,
    source_group: list[Sentence],
    target_group: list[Sentence],
    embedding_backend: EmbeddingBackend,
    config: SpanAlignerConfig,
    source_lang: str,
    target_lang: str,
) -> None:
    if len(source_group) != 1 or len(target_group) != 1:
        sentence_candidate.recursion_stop_reason = "non_atomic_sentence_group"
        return

    decision = decide_span_descent(
        alignment_confidence=sentence_candidate.alignment_confidence,
        score_components=sentence_candidate.score_components,
        config=config.descent_config,
    )
    if not decision.should_descend:
        sentence_candidate.recursion_stop_reason = decision.stop_reason
        return

    source_sentence = source_group[0]
    target_sentence = target_group[0]
    sentence_candidate.child_alignment_artifact = align_sentence_spans(
        source_sentence,
        target_sentence,
        embedding_backend=embedding_backend,
        config=config,
        source_lang=source_lang,
        target_lang=target_lang,
    )


def align_sentence_spans(
    source_sentence: Sentence,
    target_sentence: Sentence,
    *,
    embedding_backend: EmbeddingBackend,
    config: SpanAlignerConfig,
    source_lang: str,
    target_lang: str,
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
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if callable(prepare_texts):
        prepare_texts([candidate.text for candidate in source_candidates + target_candidates])

    paragraph_config = config.paragraph_config or ParagraphAlignerConfig()
    ranked: list[AlignmentCandidate] = []
    candidate_index = 0
    for source_candidate in source_candidates:
        for target_candidate in target_candidates:
            score_components = score_paragraph_pair_texts(
                source_candidate.text,
                target_candidate.text,
                embedding_backend=embedding_backend,
                config=paragraph_config,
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
                        token.lemma
                        for token in _tokens_in_candidate_span(
                            source_analysis.sentences[0],
                            source_candidate.char_start,
                            source_candidate.char_end,
                        )
                    ),
                    target_lemmas=_unique_lemmas(
                        token.lemma
                        for token in _tokens_in_candidate_span(
                            target_analysis.sentences[0],
                            target_candidate.char_start,
                            target_candidate.char_end,
                        )
                    ),
                )
            )

    ranked = _deduplicate_span_candidates(ranked)
    ranked.sort(key=lambda item: item.alignment_confidence, reverse=True)
    if config.token_config is not None:
        for candidate in ranked:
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
            )
    return AlignmentArtifact(
        artifact_id=f"{source_sentence.id}__{target_sentence.id}__span_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="span",
        source_parent_unit_id=source_sentence.id,
        target_parent_unit_id=target_sentence.id,
        candidates=ranked if config.max_candidates is None else ranked[: config.max_candidates],
    )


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
