from hybrydyzer.profiles.loader import load_book_profile


def test_load_book_profile_reads_szwejk_parallel_cutoff() -> None:
    profile = load_book_profile("szwejk")

    assert profile.book_profile_id == "szwejk"
    assert profile.parallel_text_scopes["pl"].common_source_span is not None
    assert profile.parallel_text_scopes["pl"].common_source_span.end_unit_id == (
        "book-pl-przygody-dobrego-wojaka-szwejka-podczas-wojny-swiatowej-ch-029-p-0393"
    )
    assert profile.parallel_text_scopes["cs"].common_source_span is not None
    assert profile.parallel_text_scopes["cs"].common_source_span.end_unit_id == (
        "book-cs-osudy-dobreho-vojaka-svejka-za-svetove-valky-ch-029-p-0314"
    )
