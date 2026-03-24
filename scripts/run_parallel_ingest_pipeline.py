"""Run the ingest/preprocess pipeline for a source/target EPUB pair."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrydyzer.pipeline.parallel_ingest_pipeline import run_parallel_ingest_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--target-epub-path", required=True)
    parser.add_argument("--target-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-manifest-id", required=True)
    parser.add_argument("--target-manifest-id", required=True)
    parser.add_argument("--ingest-config-version", type=int, default=1)
    args = parser.parse_args()

    result = run_parallel_ingest_pipeline(
        source_epub_path=Path(args.source_epub_path),
        source_lang=args.source_lang,
        target_epub_path=Path(args.target_epub_path),
        target_lang=args.target_lang,
        book_profile_id=args.book_profile,
        output_dir=Path(args.output_dir),
        source_manifest_id=args.source_manifest_id,
        target_manifest_id=args.target_manifest_id,
        ingest_config_version=args.ingest_config_version,
    )
    print(result.source_parallel_snapshot_path)
    print(result.target_parallel_snapshot_path)


if __name__ == "__main__":
    main()
