"""Run paragraph alignment for a source/target EPUB pair."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hybrydyzer.alignment.embeddings import build_embedding_backend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig
from hybrydyzer.alignment.token_aligner import TokenAlignerConfig
from hybrydyzer.alignment.sentence_aligner import SentenceAlignerConfig, SpanAlignerConfig
from hybrydyzer.alignment.span_descent import SpanDescentConfig
from hybrydyzer.dictionary import DictionaryMatcher, load_bilingual_dictionary
from hybrydyzer.paths import REPO_ROOT
from hybrydyzer.profiles.loader import load_language_pair_profile
from hybrydyzer.text_analysis import StanzaAnalysisBackend
from hybrydyzer.pipeline.parallel_ingest_pipeline import run_parallel_ingest_pipeline
from hybrydyzer.pipeline.paragraph_alignment_pipeline import (
    create_alignment_profiler,
    run_paragraph_alignment_pipeline,
    summarize_alignment_profiling,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-epub-path", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--source-snapshot-json")
    parser.add_argument("--target-snapshot-json")
    parser.add_argument("--language-pair-profile")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-manifest-id", required=True)
    parser.add_argument("--target-manifest-id", required=True)
    parser.add_argument("--ingest-config-version", type=int, default=1)
    parser.add_argument("--with-sentence-alignment", action="store_true")
    parser.add_argument("--with-span-alignment", action="store_true")
    parser.add_argument("--with-token-alignment", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--chapter-from", type=int)
    parser.add_argument("--chapter-to", type=int)
    parser.add_argument("--profiling-json")
    parser.add_argument("--lower-alignment-workers", type=int, default=1)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    checkpoints_dir = work_dir / "alignment_checkpoints"
    progress_json_path = work_dir / "alignment_progress.json"
    lower_progress_json_path = work_dir / "lower_alignment_progress.json"

    if args.source_snapshot_json and args.target_snapshot_json:
        source_payload = json.loads(Path(args.source_snapshot_json).read_text(encoding="utf-8"))
        target_payload = json.loads(Path(args.target_snapshot_json).read_text(encoding="utf-8"))
    else:
        ingest_result = run_parallel_ingest_pipeline(
            source_epub_path=Path(args.source_epub_path),
            source_lang=args.source_lang,
            target_epub_path=Path(args.target_epub_path),
            target_lang=args.target_lang,
            book_profile_id=args.book_profile,
            output_dir=work_dir,
            source_manifest_id=args.source_manifest_id,
            target_manifest_id=args.target_manifest_id,
            ingest_config_version=args.ingest_config_version,
        )

        source_payload = json.loads(ingest_result.source_parallel_snapshot_path.read_text(encoding="utf-8"))
        target_payload = json.loads(ingest_result.target_parallel_snapshot_path.read_text(encoding="utf-8"))

    from hybrydyzer.models.ingest import ParsedCorpusSnapshot

    source_snapshot = ParsedCorpusSnapshot.model_validate(source_payload)
    target_snapshot = ParsedCorpusSnapshot.model_validate(target_payload)
    source_snapshot, target_snapshot = _slice_snapshots(
        source_snapshot,
        target_snapshot,
        chapter_from=args.chapter_from,
        chapter_to=args.chapter_to,
    )
    profiler = create_alignment_profiler(source_snapshot, target_snapshot) if args.profiling_json else None
    backend = build_embedding_backend(args.model)
    sentence_config = None
    if args.with_sentence_alignment or args.with_span_alignment:
        sentence_config = SentenceAlignerConfig(paragraph_config=ParagraphAlignerConfig())
    if args.with_span_alignment:
        span_config = SpanAlignerConfig(
            analysis_backend=StanzaAnalysisBackend(use_gpu=True),
            descent_config=SpanDescentConfig(),
        )
        if args.with_token_alignment:
            token_matcher = None
            if args.language_pair_profile:
                token_matcher = _build_forward_dictionary_matcher(args.language_pair_profile, backend)
            span_config = SpanAlignerConfig(
                analysis_backend=span_config.analysis_backend,
                paragraph_config=span_config.paragraph_config,
                descent_config=span_config.descent_config,
                candidate_config=span_config.candidate_config,
                max_candidates=span_config.max_candidates,
                token_config=TokenAlignerConfig(forward_matcher=token_matcher),
            )
        sentence_config = SentenceAlignerConfig(
            paragraph_config=ParagraphAlignerConfig(),
            span_config=span_config,
        )

    run_start = time.time()

    def progress_callback(completed: int, total: int, chapter_seconds: float, eta_seconds: float | None) -> None:
        elapsed_seconds = time.time() - run_start
        payload = {
            "completed_chapters": completed,
            "total_chapters": total,
            "chapter_seconds": chapter_seconds,
            "elapsed_seconds": elapsed_seconds,
            "eta_seconds": eta_seconds,
            "model": args.model,
            "with_sentence_alignment": args.with_sentence_alignment or args.with_span_alignment,
            "with_span_alignment": args.with_span_alignment,
            "with_token_alignment": args.with_token_alignment,
        }
        progress_json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        eta_label = "unknown" if eta_seconds is None else _format_seconds(eta_seconds)
        print(
            f"[{completed}/{total}] chapter={chapter_seconds:.1f}s "
            f"elapsed={_format_seconds(elapsed_seconds)} eta={eta_label}",
            flush=True,
        )

    def lower_alignment_progress_callback(
        chapter_index: int,
        completed_candidates: int,
        total_candidates: int,
        candidate_id: str,
    ) -> None:
        elapsed_seconds = time.time() - run_start
        payload = {
            "chapter_index": chapter_index,
            "completed_candidates": completed_candidates,
            "total_candidates": total_candidates,
            "elapsed_seconds": elapsed_seconds,
            "last_completed_candidate_id": candidate_id,
        }
        lower_progress_json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[chapter {chapter_index}] lower {completed_candidates}/{total_candidates} "
            f"elapsed={_format_seconds(elapsed_seconds)} last={candidate_id}",
            flush=True,
        )

    artifact = run_paragraph_alignment_pipeline(
        source_snapshot,
        target_snapshot,
        backend,
        config=ParagraphAlignerConfig(),
        sentence_config=sentence_config,
        language_pair_profile_id=args.language_pair_profile,
        checkpoint_dir=checkpoints_dir,
        resume=args.resume,
        progress_callback=progress_callback,
        profiler=profiler,
        lower_alignment_workers=args.lower_alignment_workers,
        lower_alignment_progress_callback=lower_alignment_progress_callback,
    )
    Path(args.output_json).write_text(
        json.dumps(artifact.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.profiling_json and profiler is not None:
        profiling_payload = {
            "profiling": profiler.model().model_dump(mode="json"),
            "summary": summarize_alignment_profiling(profiler.model()),
        }
        Path(args.profiling_json).write_text(
            json.dumps(profiling_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(args.output_json)


def _format_seconds(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _slice_snapshots(source_snapshot, target_snapshot, *, chapter_from: int | None, chapter_to: int | None):
    if chapter_from is None and chapter_to is None:
        return source_snapshot, target_snapshot
    lower = chapter_from or 1
    upper = chapter_to or len(source_snapshot.chapters)
    source_snapshot.chapters = [
        chapter for chapter in source_snapshot.chapters if lower <= chapter.index <= upper
    ]
    target_snapshot.chapters = [
        chapter for chapter in target_snapshot.chapters if lower <= chapter.index <= upper
    ]
    return source_snapshot, target_snapshot


def _build_forward_dictionary_matcher(language_pair_profile_id: str, embedding_backend) -> DictionaryMatcher:
    profile = load_language_pair_profile(language_pair_profile_id)
    if profile.dictionary_resource_path is None:
        raise ValueError(f"language_pair_profile has no dictionary_resource_path: {language_pair_profile_id}")
    dictionary_path = Path(profile.dictionary_resource_path)
    if not dictionary_path.is_absolute():
        dictionary_path = REPO_ROOT / dictionary_path
    dictionary = load_bilingual_dictionary(dictionary_path)
    return DictionaryMatcher(dictionary, semantic_similarity_adapter=embedding_backend.similarity)


if __name__ == "__main__":
    main()
