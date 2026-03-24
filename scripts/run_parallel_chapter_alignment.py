"""Run full-text alignment in parallel chapter shards with progress aggregation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from hybrydyzer.models.alignment import AlignmentRunArtifact
from hybrydyzer.models.ingest import ParsedCorpusSnapshot
from hybrydyzer.pipeline.parallel_ingest_pipeline import run_parallel_ingest_pipeline
from hybrydyzer.pipeline.parallel_paragraph_alignment_pipeline import (
    ChapterRange,
    merge_alignment_run_artifacts,
    plan_chapter_ranges,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-epub-path", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--language-pair-profile")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-manifest-id", required=True)
    parser.add_argument("--target-manifest-id", required=True)
    parser.add_argument("--ingest-config-version", type=int, default=1)
    parser.add_argument("--model", default="intfloat/multilingual-e5-base")
    parser.add_argument("--parallel-workers", type=int, default=2)
    parser.add_argument("--with-sentence-alignment", action="store_true")
    parser.add_argument("--with-span-alignment", action="store_true")
    parser.add_argument("--with-token-alignment", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ingest_dir = work_dir / "ingest"
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    aggregate_progress_path = work_dir / "parallel_alignment_progress.json"

    ingest_result = run_parallel_ingest_pipeline(
        source_epub_path=Path(args.source_epub_path),
        source_lang=args.source_lang,
        target_epub_path=Path(args.target_epub_path),
        target_lang=args.target_lang,
        book_profile_id=args.book_profile,
        output_dir=ingest_dir,
        source_manifest_id=args.source_manifest_id,
        target_manifest_id=args.target_manifest_id,
        ingest_config_version=args.ingest_config_version,
    )

    source_snapshot = ParsedCorpusSnapshot.model_validate(
        json.loads(ingest_result.source_parallel_snapshot_path.read_text(encoding="utf-8"))
    )
    total_chapters = len(source_snapshot.chapters)
    chapter_ranges = plan_chapter_ranges(total_chapters, args.parallel_workers)

    run_start = time.time()
    processes: list[tuple[ChapterRange, Path, Path, subprocess.Popen[str]]] = []
    for chapter_range in chapter_ranges:
        shard_name = f"chapters_{chapter_range.chapter_from:03d}_{chapter_range.chapter_to:03d}"
        shard_dir = shards_dir / shard_name
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_output_path = shard_dir / "alignment_run.json"
        command = [
            sys.executable,
            "scripts/run_paragraph_alignment_pipeline.py",
            "--source-epub-path",
            args.source_epub_path,
            "--source-lang",
            args.source_lang,
            "--target-epub-path",
            args.target_epub_path,
            "--target-lang",
            args.target_lang,
            "--book-profile",
            args.book_profile,
            "--source-snapshot-json",
            str(ingest_result.source_parallel_snapshot_path),
            "--target-snapshot-json",
            str(ingest_result.target_parallel_snapshot_path),
            "--output-json",
            str(shard_output_path),
            "--work-dir",
            str(shard_dir),
            "--source-manifest-id",
            args.source_manifest_id,
            "--target-manifest-id",
            args.target_manifest_id,
            "--ingest-config-version",
            str(args.ingest_config_version),
            "--model",
            args.model,
            "--chapter-from",
            str(chapter_range.chapter_from),
            "--chapter-to",
            str(chapter_range.chapter_to),
        ]
        if args.language_pair_profile:
            command.extend(["--language-pair-profile", args.language_pair_profile])
        if args.with_sentence_alignment:
            command.append("--with-sentence-alignment")
        if args.with_span_alignment:
            command.append("--with-span-alignment")
        if args.with_token_alignment:
            command.append("--with-token-alignment")
        if args.resume:
            command.append("--resume")

        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = "src" if not existing_pythonpath else f"src:{existing_pythonpath}"
        process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=env, text=True)
        processes.append((chapter_range, shard_dir, shard_output_path, process))

    while True:
        completed_processes = 0
        completed_chapters = 0
        estimated_seconds_sum = 0.0
        estimated_chapter_count = 0

        for chapter_range, shard_dir, _, process in processes:
            progress_payload = _read_progress(shard_dir / "alignment_progress.json")
            if progress_payload is not None:
                completed_chapters += int(progress_payload.get("completed_chapters", 0))
                shard_elapsed = float(progress_payload.get("elapsed_seconds", 0.0))
                shard_completed = int(progress_payload.get("completed_chapters", 0))
                if shard_completed > 0:
                    estimated_seconds_sum += shard_elapsed
                    estimated_chapter_count += shard_completed
            if process.poll() is not None:
                completed_processes += 1

        elapsed_seconds = time.time() - run_start
        eta_seconds = None
        if estimated_chapter_count > 0:
            average_chapter_seconds = estimated_seconds_sum / estimated_chapter_count
            eta_seconds = average_chapter_seconds * max(0, total_chapters - completed_chapters)

        aggregate_payload = {
            "completed_processes": completed_processes,
            "total_processes": len(processes),
            "completed_chapters": completed_chapters,
            "total_chapters": total_chapters,
            "elapsed_seconds": elapsed_seconds,
            "eta_seconds": eta_seconds,
            "model": args.model,
            "parallel_workers": args.parallel_workers,
            "chapter_ranges": [
                {"chapter_from": item.chapter_from, "chapter_to": item.chapter_to}
                for item in chapter_ranges
            ],
        }
        aggregate_progress_path.write_text(
            json.dumps(aggregate_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        eta_label = "unknown" if eta_seconds is None else _format_seconds(eta_seconds)
        print(
            f"[workers {completed_processes}/{len(processes)}] "
            f"[chapters {completed_chapters}/{total_chapters}] "
            f"elapsed={_format_seconds(elapsed_seconds)} eta={eta_label}",
            flush=True,
        )
        if completed_processes == len(processes):
            break
        time.sleep(10)

    for _, _, _, process in processes:
        return_code = process.wait()
        if return_code != 0:
            raise SystemExit(return_code)

    shard_artifacts: list[AlignmentRunArtifact] = []
    for _, _, shard_output_path, _ in processes:
        payload = json.loads(shard_output_path.read_text(encoding="utf-8"))
        shard_artifacts.append(AlignmentRunArtifact.model_validate(payload))

    merged_artifact = merge_alignment_run_artifacts(shard_artifacts)
    output_path = Path(args.output_json)
    output_path.write_text(
        json.dumps(merged_artifact.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output_path)


def _read_progress(progress_path: Path) -> dict[str, object] | None:
    if not progress_path.exists():
        return None
    return json.loads(progress_path.read_text(encoding="utf-8"))


def _format_seconds(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


if __name__ == "__main__":
    main()
