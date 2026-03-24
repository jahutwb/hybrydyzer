from hybrydyzer.ingest.sources import collect_raw_sources, load_corpus_snapshot_summary


def test_collect_raw_sources_detects_primary_epubs() -> None:
    sources = collect_raw_sources()

    assert "pl" in sources
    assert "cs" in sources
    assert any(item.path.suffix == ".epub" and item.is_primary for item in sources["pl"])
    assert any(item.path.suffix == ".epub" and item.is_primary for item in sources["cs"])


def test_load_corpus_snapshot_summary_reads_known_szwejk_mismatch() -> None:
    summary = load_corpus_snapshot_summary()

    assert "pl_szwejk.json" in summary
    assert "cs_szwejk.json" in summary
    assert summary["pl_szwejk.json"].chapter_count == 33
    assert summary["cs_szwejk.json"].chapter_count == 29
