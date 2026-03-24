"""Run the Szwejk paragraph-pair embedding benchmark for one or more models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrydyzer.alignment.benchmark_runner import run_szwejk_embedding_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-epub-path", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--ingest-config-version", type=int, default=1)
    args = parser.parse_args()

    run_result = run_szwejk_embedding_benchmark(
        source_epub_path=Path(args.source_epub_path),
        source_lang=args.source_lang,
        target_epub_path=Path(args.target_epub_path),
        target_lang=args.target_lang,
        book_profile_id=args.book_profile,
        model_names=args.model,
        ingest_config_version=args.ingest_config_version,
    )
    payload = [
        {
            "model_id": result.model_id,
            "example_count": result.example_count,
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
        for result in run_result.results
    ]
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
