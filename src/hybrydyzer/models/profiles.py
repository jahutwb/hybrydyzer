"""Models for deployment profiles."""

from __future__ import annotations

from .common import StrictModel
from .ingest import ParallelTextScope


class BookProfile(StrictModel):
    book_profile_id: str
    title: str
    parallel_text_scopes: dict[str, ParallelTextScope]


class LanguagePairProfile(StrictModel):
    language_pair_profile_id: str
    source_lang: str
    target_lang: str
    lemmatizer_backend: str
    dictionary_resource_path: str | None = None
