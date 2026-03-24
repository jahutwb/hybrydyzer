from hybrydyzer.profiles.loader import load_language_pair_profile


def test_load_language_pair_profile_reads_pl_cs_dictionary_setup() -> None:
    profile = load_language_pair_profile("pl-cs")

    assert profile.language_pair_profile_id == "pl-cs"
    assert profile.source_lang == "pl"
    assert profile.target_lang == "cs"
    assert profile.lemmatizer_backend == "stanza"
    assert profile.dictionary_resource_path is not None
