from pathlib import Path

from hybrydyzer.config.loader import load_hybridization_config, load_yaml


def test_load_yaml_reads_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("version: 1\nname: test\n", encoding="utf-8")

    result = load_yaml(config_path)

    assert result == {"version": 1, "name": "test"}


def test_load_hybridization_config_builds_runtime_model(tmp_path: Path) -> None:
    config_path = tmp_path / "hybridization.yaml"
    config_path.write_text(
        """
version: 1
source_lang: pl
target_lang: cs
reader_model_id: default_reader
target_curve:
  mode: derived_from_instant_curve
  instant_curve:
    type: linear
    start: 0.1
    end: 1.0
selection_policy:
  free:
    enabled: true
    require_all_lemmas_familiar: true
    prefer_larger_candidate_on_full_containment: true
    report_partial_overlap_cases: true
  budget:
    enabled: true
    iterative: true
    only_if_error_improves: true
    stop_when_no_candidate_reduces_error: true
    ranking:
      mode: weighted_sum
      score_components:
        - name: error_improvement
          weight: 0.6
        - name: alignment_confidence
          weight: 0.25
        - name: marginal_gain
          weight: 0.1
        - name: novelty_bonus
          weight: 0.05
      tie_breakers:
        - higher_alignment_confidence
        - higher_marginal_gain
        - earlier_source_start
        - longer_source_span
        - candidate_id_asc
thresholds:
  min_alignment_confidence:
    token: 0.72
    span: 0.68
    sentence: 0.74
    paragraph: 0.8
""".strip()
        + "\n",
        encoding="utf-8",
    )

    config = load_hybridization_config(config_path)
    runner_config = config.to_runner_config()

    assert config.reader_model_id == "default_reader"
    assert config.selection_policy.budget.ranking.mode == "weighted_sum"
    assert config.selection_policy.budget.ranking.tie_breakers[0] == "higher_alignment_confidence"
    assert runner_config.instant_curve.evaluate(0.0) == 0.1
    assert runner_config.instant_curve.evaluate(1.0) == 1.0
    assert runner_config.budget_ranking.mode == "weighted_sum"
