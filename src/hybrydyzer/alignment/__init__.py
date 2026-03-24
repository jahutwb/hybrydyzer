"""Alignment package."""
"""Alignment helpers."""

from .benchmark import (
    ParagraphPairBenchmarkExample,
    ParagraphPairBenchmarkResult,
    build_paragraph_pair_benchmark_examples,
    evaluate_paragraph_pair_benchmark,
    load_paragraph_pair_benchmark_spec,
)
from .calibration import (
    ParagraphScoringCalibrationCandidate,
    ParagraphScoringCalibrationResult,
    evaluate_paragraph_scoring_candidates,
    select_best_paragraph_scoring_candidate,
)
from .dependency_span_candidates import (
    DependencySpanCandidate,
    DependencySpanCandidateConfig,
    build_dependency_subtree_span_candidates,
)
from .embeddings import EmbeddingBackend, build_embedding_backend
from .paragraph_aligner import ParagraphAlignerConfig, align_chapter_paragraphs, score_paragraph_pair_texts
from .sentence_aligner import SentenceAlignerConfig, align_paragraph_sentences
from .span_aligner import SpanAlignerConfig, align_sentence_spans, attach_span_alignment_to_sentence_candidate
from .span_descent import SpanDescentConfig, SpanDescentDecision, decide_span_descent
from .token_aligner import TokenAlignerConfig, attach_token_alignment_to_span_candidate

__all__ = [
    "DependencySpanCandidate",
    "DependencySpanCandidateConfig",
    "EmbeddingBackend",
    "ParagraphAlignerConfig",
    "ParagraphPairBenchmarkExample",
    "ParagraphPairBenchmarkResult",
    "ParagraphScoringCalibrationCandidate",
    "ParagraphScoringCalibrationResult",
    "SentenceAlignerConfig",
    "SpanAlignerConfig",
    "SpanDescentConfig",
    "SpanDescentDecision",
    "TokenAlignerConfig",
    "align_chapter_paragraphs",
    "align_paragraph_sentences",
    "align_sentence_spans",
    "attach_span_alignment_to_sentence_candidate",
    "attach_token_alignment_to_span_candidate",
    "build_dependency_subtree_span_candidates",
    "build_embedding_backend",
    "build_paragraph_pair_benchmark_examples",
    "decide_span_descent",
    "evaluate_paragraph_pair_benchmark",
    "evaluate_paragraph_scoring_candidates",
    "load_paragraph_pair_benchmark_spec",
    "score_paragraph_pair_texts",
    "select_best_paragraph_scoring_candidate",
]
