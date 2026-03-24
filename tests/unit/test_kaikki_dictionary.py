from __future__ import annotations

from hybrydyzer.dictionary.kaikki import (
    import_kaikki_bilingual_dictionary,
    merge_bilingual_dictionaries,
)
from hybrydyzer.dictionary.matcher import DictionaryMatcher, invert_bilingual_dictionary
from hybrydyzer.paths import REPO_ROOT


def test_import_kaikki_bilingual_dictionary_reads_bidirectional_entries() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"

    dictionary = import_kaikki_bilingual_dictionary(
        path=fixture_path,
        source_lang="pl",
        target_lang="cs",
    )

    assert dictionary.source_lang == "pl"
    assert dictionary.target_lang == "cs"
    assert dictionary.entries["wojak"].target_lemmas == ["voják", "vojín"]
    assert dictionary.entries["dobry"].target_lemmas == ["dobrý"]


def test_dictionary_matcher_supports_exact_and_normalized_matches() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"
    dictionary = import_kaikki_bilingual_dictionary(
        path=fixture_path,
        source_lang="pl",
        target_lang="cs",
    )
    matcher = DictionaryMatcher(dictionary)

    exact = matcher.dictionary_match("wojak", "voják")
    normalized = matcher.dictionary_match("dobry", "dobry")
    missing = matcher.dictionary_match("wojak", "hrad")

    assert exact.match_kind == "exact_dictionary"
    assert exact.is_match is True
    assert normalized.match_kind == "normalized_dictionary"
    assert normalized.is_match is True
    assert missing.is_match is False
    assert missing.match_kind == "none"


def test_dictionary_matcher_supports_soft_cognate_only_with_semantic_support() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"
    dictionary = import_kaikki_bilingual_dictionary(
        path=fixture_path,
        source_lang="pl",
        target_lang="cs",
    )
    matcher = DictionaryMatcher(
        dictionary,
        semantic_similarity_adapter=lambda source, target: 0.92 if (source, target) == ("zamek", "zámek") else 0.1,
    )
    cognate = matcher.dictionary_match("zamek", "zámek")
    missing = matcher.dictionary_match("zamek", "hrad")

    assert cognate.is_match is True
    assert cognate.match_kind == "soft_cognate"
    assert missing.is_match is False
    assert missing.match_kind == "none"


def test_merge_bilingual_dictionaries_adds_reverse_side_evidence() -> None:
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "kaikki_pl_cs_sample.jsonl"
    forward = import_kaikki_bilingual_dictionary(fixture_path, "pl", "cs")
    reverse_source = import_kaikki_bilingual_dictionary(fixture_path, "cs", "pl")

    merged = merge_bilingual_dictionaries(forward, invert_bilingual_dictionary(reverse_source))

    assert "Szwejk" in merged.entries
    assert merged.entries["wojak"].target_lemmas == ["voják", "vojín"]
