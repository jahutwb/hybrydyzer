"""Calibrate paragraph-alignment scoring on the Szwejk benchmark fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrydyzer.alignment.benchmark import build_paragraph_pair_benchmark_examples, load_paragraph_pair_benchmark_spec
from hybrydyzer.alignment.benchmark_runner import _build_parallel_snapshot
from hybrydyzer.alignment.calibration import (
    ParagraphScoringCalibrationCandidate,
    evaluate_paragraph_scoring_candidates,
    select_best_paragraph_scoring_candidate,
)
from hybrydyzer.alignment.embeddings import build_embedding_backend
from hybrydyzer.language_pairs.runtime import build_lexical_coverage_scorer
from hybrydyzer.paths import PROFILES_DIR
from hybrydyzer.profiles.loader import load_language_pair_profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-epub-path", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--language-pair-profile", required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--output-json")
    parser.add_argument("--ingest-config-version", type=int, default=1)
    args = parser.parse_args()

    source_snapshot = _build_parallel_snapshot(
        epub_path=Path(args.source_epub_path),
        source_lang=args.source_lang,
        manifest_id=f"{args.source_lang}_{args.book_profile}_score_calibration",
        book_profile_id=args.book_profile,
        ingest_config_version=args.ingest_config_version,
    )
    target_snapshot = _build_parallel_snapshot(
        epub_path=Path(args.target_epub_path),
        source_lang=args.target_lang,
        manifest_id=f"{args.target_lang}_{args.book_profile}_score_calibration",
        book_profile_id=args.book_profile,
        ingest_config_version=args.ingest_config_version,
    )
    spec = load_paragraph_pair_benchmark_spec(
        PROFILES_DIR / "books" / f"{args.book_profile}_embedding_benchmark.json"
    )
    examples = build_paragraph_pair_benchmark_examples(spec, source_snapshot, target_snapshot)
    backend = build_embedding_backend(args.model)
    profile = load_language_pair_profile(args.language_pair_profile)

    candidates = [
        ParagraphScoringCalibrationCandidate(
            candidate_id="baseline",
            soft_cognate_form_threshold=0.55,
            soft_cognate_semantic_threshold=0.70,
        ),
        ParagraphScoringCalibrationCandidate(
            candidate_id="strict_cognate",
            soft_cognate_form_threshold=0.65,
            soft_cognate_semantic_threshold=0.80,
        ),
        ParagraphScoringCalibrationCandidate(
            candidate_id="cognate_heavy",
            soft_cognate_form_threshold=0.55,
            soft_cognate_semantic_threshold=0.70,
            embedding_weight=0.60,
            lexical_weight=0.12,
            form_similarity_weight=0.10,
            number_weight=0.05,
            anchor_weight=0.03,
        ),
    ]

    results = evaluate_paragraph_scoring_candidates(
        examples,
        embedding_backend=backend,
        lexical_scorer_factory=lambda form_threshold, semantic_threshold: build_lexical_coverage_scorer(
            profile,
            use_gpu=True,
            semantic_similarity_adapter=backend.similarity,
            soft_cognate_form_threshold=form_threshold,
            soft_cognate_semantic_threshold=semantic_threshold,
        ),
        candidates=candidates,
    )
    best = select_best_paragraph_scoring_candidate(results)
    payload = {
        "model_id": backend.model_id,
        "best_candidate_id": best.candidate_id,
        "results": [
            {
                "candidate_id": result.candidate_id,
                "top1_accuracy": result.top1_accuracy,
                "mean_reciprocal_rank": result.mean_reciprocal_rank,
                "examples": [
                    {
                        "example_id": example.example_id,
                        "positive_rank": example.positive_rank,
                        "positive_score": example.positive_score,
                        "top_candidate_score": example.top_candidate_score,
                        "top_candidate_is_positive": example.top_candidate_is_positive,
                    }
                    for example in result.examples
                ],
            }
            for result in results
        ],
    }
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
