"""Run the ingest/preprocess pipeline for a single EPUB source."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrydyzer.pipeline.ingest_pipeline import run_ingest_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epub-path", required=True)
    parser.add_argument("--source-lang", required=True)
    parser.add_argument("--book-profile", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest-id", required=True)
    parser.add_argument("--ingest-config-version", type=int, default=1)
    args = parser.parse_args()

    result = run_ingest_pipeline(
        epub_path=Path(args.epub_path),
        source_lang=args.source_lang,
        book_profile_id=args.book_profile,
        output_dir=Path(args.output_dir),
        manifest_id=args.manifest_id,
        ingest_config_version=args.ingest_config_version,
    )
    print(result.manifest_path)
    print(result.full_snapshot_path)
    print(result.parallel_snapshot_path)


if __name__ == "__main__":
    main()
