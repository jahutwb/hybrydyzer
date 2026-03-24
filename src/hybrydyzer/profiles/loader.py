"""Profile loaders."""

from __future__ import annotations

from hybrydyzer.config.loader import load_yaml
from hybrydyzer.models.profiles import BookProfile, LanguagePairProfile
from hybrydyzer.paths import PROFILES_DIR


def load_book_profile(book_profile_id: str) -> BookProfile:
    """Load a book profile from the repository-local profiles directory."""

    path = PROFILES_DIR / "books" / f"{book_profile_id}.yaml"
    payload = load_yaml(path)
    return BookProfile.model_validate(payload)


def load_language_pair_profile(language_pair_profile_id: str) -> LanguagePairProfile:
    """Load a language-pair profile from the repository-local profiles directory."""

    path = PROFILES_DIR / "language_pairs" / f"{language_pair_profile_id}.yaml"
    payload = load_yaml(path)
    return LanguagePairProfile.model_validate(payload)
