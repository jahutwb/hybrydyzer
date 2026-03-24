from pathlib import Path

from hybrydyzer.language_pairs.runtime import build_lexical_coverage_scorer
from hybrydyzer.paths import REPO_ROOT
from hybrydyzer.profiles.loader import load_language_pair_profile


def test_build_lexical_coverage_scorer_from_language_pair_profile() -> None:
    profile = load_language_pair_profile("pl-cs")
    scorer = build_lexical_coverage_scorer(
        profile,
        dictionary_override_path=REPO_ROOT / "tests" / "fixtures" / "pl_cs_dictionary_sample.json",
    )

    result = scorer.score("dobry wojak", "dobrý voják")

    assert result.source_to_target_coverage == 1.0
    assert result.target_to_source_coverage == 1.0


def test_build_lexical_coverage_scorer_supports_soft_cognate_semantic_adapter() -> None:
    profile = load_language_pair_profile("pl-cs")
    scorer = build_lexical_coverage_scorer(
        profile,
        dictionary_override_path=REPO_ROOT / "tests" / "fixtures" / "pl_cs_dictionary_sample.json",
        semantic_similarity_adapter=lambda source, target: 0.91 if (source, target) == ("wojak", "voják") else 0.1,
        use_gpu=False,
    )

    result = scorer.score("wojak", "voják")

    assert result.source_to_target_coverage == 1.0
