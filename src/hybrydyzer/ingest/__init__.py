"""EPUB ingest and corpus snapshot package."""

from .epub import build_source_manifest_from_epub, parse_epub_to_snapshot
from .preprocess import apply_book_parallel_scope, apply_parallel_text_scope

__all__ = [
    "apply_book_parallel_scope",
    "apply_parallel_text_scope",
    "build_source_manifest_from_epub",
    "parse_epub_to_snapshot",
]
