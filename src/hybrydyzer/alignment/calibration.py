"""Calibration helpers for paragraph-level alignment scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from hybrydyzer.alignment.benchmark import ParagraphPairBenchmarkExample
from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, score_paragraph_pair_texts


@dataclass(frozen=True)
class ParagraphScoringCalibrationCandidate:
    candidate_id: str
    soft_cognate_form_threshold: float
    soft_cognate_semantic_threshold: float
    embedding_weight: float = 0.70
    length_weight: float = 0.10
    lexical_weight: float = 0.10
    form_similarity_weight: float = 0.05
    number_weight: float = 0.05
    anchor_weight: float = 0.03


@dataclass(frozen=True)
class ParagraphScoringCalibrationExampleResult:
    example_id: str
    positive_rank: int
    positive_score: float
    top_candidate_score: float
    top_candidate_is_positive: bool


@dataclass(frozen=True)
class ParagraphScoringCalibrationResult:
    candidate_id: str
    top1_accuracy: float
    mean_reciprocal_rank: float
    examples: list[ParagraphScoringCalibrationExampleResult]


def evaluate_paragraph_scoring_candidates(
    examples: list[ParagraphPairBenchmarkExample],
    embedding_backend: EmbeddingBackend,
    lexical_scorer_factory: Callable[[float, float], LexicalCoverageScorer],
    candidates: list[ParagraphScoringCalibrationCandidate],
) -> list[ParagraphScoringCalibrationResult]:
    results: list[ParagraphScoringCalibrationResult] = []
    for candidate in candidates:
        lexical_scorer = lexical_scorer_factory(
            candidate.soft_cognate_form_threshold,
            candidate.soft_cognate_semantic_threshold,
        )
        config = ParagraphAlignerConfig(
            embedding_weight=candidate.embedding_weight,
            length_weight=candidate.length_weight,
            lexical_weight=candidate.lexical_weight,
            form_similarity_weight=candidate.form_similarity_weight,
            number_weight=candidate.number_weight,
            anchor_weight=candidate.anchor_weight,
            lexical_scorer=lexical_scorer,
        )
        results.append(_evaluate_candidate(candidate.candidate_id, examples, embedding_backend, config))
    return results


def select_best_paragraph_scoring_candidate(
    results: list[ParagraphScoringCalibrationResult],
) -> ParagraphScoringCalibrationResult:
    if not results:
        raise ValueError("At least one calibration result is required")
    return max(
        results,
        key=lambda result: (result.top1_accuracy, result.mean_reciprocal_rank, result.candidate_id),
    )


def _evaluate_candidate(
    candidate_id: str,
    examples: list[ParagraphPairBenchmarkExample],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
) -> ParagraphScoringCalibrationResult:
    ranked_examples: list[ParagraphScoringCalibrationExampleResult] = []
    reciprocal_ranks: list[float] = []
    top1_hits = 0

    for example in examples:
        scored_candidates = [
            (
                score_paragraph_pair_texts(
                    example.source_text,
                    example.target_text,
                    embedding_backend=embedding_backend,
                    config=config,
                )["total_score"],
                True,
            )
        ]
        scored_candidates.extend(
            (
                score_paragraph_pair_texts(
                    example.source_text,
                    negative_target_text,
                    embedding_backend=embedding_backend,
                    config=config,
                )["total_score"],
                False,
            )
            for negative_target_text in example.negative_target_texts
        )
        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        positive_rank = next(index + 1 for index, (_, is_positive) in enumerate(scored_candidates) if is_positive)
        positive_score = next(score for score, is_positive in scored_candidates if is_positive)
        top_candidate_score, top_candidate_is_positive = scored_candidates[0]
        if positive_rank == 1:
            top1_hits += 1
        reciprocal_ranks.append(1.0 / positive_rank)
        ranked_examples.append(
            ParagraphScoringCalibrationExampleResult(
                example_id=example.example_id,
                positive_rank=positive_rank,
                positive_score=positive_score,
                top_candidate_score=top_candidate_score,
                top_candidate_is_positive=top_candidate_is_positive,
            )
        )

    example_count = len(examples)
    return ParagraphScoringCalibrationResult(
        candidate_id=candidate_id,
        top1_accuracy=top1_hits / example_count,
        mean_reciprocal_rank=sum(reciprocal_ranks) / example_count,
        examples=ranked_examples,
    )
