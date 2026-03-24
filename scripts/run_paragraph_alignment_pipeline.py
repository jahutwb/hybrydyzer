"""Run paragraph alignment for a source/target EPUB pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrydyzer.alignment.embeddings import build_embedding_backend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig
from hybrydyzer.alignment.sentence_aligner import SentenceAlignerConfig, SpanAlignerConfig
from hybrydyzer.alignment.span_descent import SpanDescentConfig
from hybrydyzer.text_analysis import StanzaAnalysisBackend
from hybrydyzer.pipeline.parallel_ingest_pipeline import run_parallel_ingest_pipeline
from hybrydyzer.pipeline.paragraph_alignment_pipeline import run_paragraph_alignment_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-epub-path", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--language-pair-profile")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-manifest-id", required=True)
    parser.add_argument("--target-manifest-id", required=True)
    parser.add_argument("--ingest-config-version", type=int, default=1)
    parser.add_argument("--with-sentence-alignment", action="store_true")
    parser.add_argument("--with-span-alignment", action="store_true")
    args = parser.parse_args()

    ingest_result = run_parallel_ingest_pipeline(
        source_epub_path=Path(args.source_epub_path),
        source_lang=args.source_lang,
        target_epub_path=Path(args.target_epub_path),
        target_lang=args.target_lang,
        book_profile_id=args.book_profile,
        output_dir=Path(args.work_dir),
        source_manifest_id=args.source_manifest_id,
        target_manifest_id=args.target_manifest_id,
        ingest_config_version=args.ingest_config_version,
    )

    source_payload = json.loads(ingest_result.source_parallel_snapshot_path.read_text(encoding="utf-8"))
    target_payload = json.loads(ingest_result.target_parallel_snapshot_path.read_text(encoding="utf-8"))

    from hybrydyzer.models.ingest import ParsedCorpusSnapshot

    source_snapshot = ParsedCorpusSnapshot.model_validate(source_payload)
    target_snapshot = ParsedCorpusSnapshot.model_validate(target_payload)
    backend = build_embedding_backend(args.model)
    sentence_config = None
    if args.with_sentence_alignment or args.with_span_alignment:
        sentence_config = SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig())
    if args.with_span_alignment:
        sentence_config = SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            span_config=SpanAlignerConfig(
                analysis_backend=StanzaAnalysisBackend(),
                descent_config=SpanDescentConfig(),
            ),
        )
    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        backend,
        config=ParagraphAlignerConfig(),
        sentence_config=sentence_config,
        language_pair_profile_id=args.language_pair_profile,
    )
    Path(args.output_json).write_text(
        json.dumps(artifact.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.output_json)


if __name__ == "__main__":
    main()
