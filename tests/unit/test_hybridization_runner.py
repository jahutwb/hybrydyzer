from __future__ import annotations

import json

from hybrydyzer.hybridization.runner import build_hybridization_plan
from hybrydyzer.models.alignment import (
    AlignmentArtifact,
    AlignmentCandidate,
    AlignmentRunArtifact,
    CharacterSpan,
)
from hybrydyzer.models.hybridization import (
    HybridizationPlan,
    HybridizationBudgetRankingConfig,
    HybridizationBudgetScoreComponent,
    HybridizationRunnerConfig,
    LinearInstantCurve,
    PiecewiseLinearInstantCurve,
    PowerInstantCurve,
    SigmoidInstantCurve,
)
from hybrydyzer.paths import EXAMPLES_DIR


def _paragraph_candidate(
    *,
    candidate_id: str,
    source_unit_id: str,
    target_unit_id: str,
    source_surface_text: str,
    target_surface_text: str,
    target_lemmas: list[str],
    confidence: float = 0.9,
) -> AlignmentCandidate:
    return AlignmentCandidate(
        candidate_id=candidate_id,
        candidate_type="paragraph",
        source_unit_ids=[source_unit_id],
        target_unit_ids=[target_unit_id],
        source_span=CharacterSpan(char_start=0, char_end=len(source_surface_text)),
        target_span=CharacterSpan(char_start=0, char_end=len(target_surface_text)),
        alignment_confidence=confidence,
        score_components={"embedding_similarity": confidence},
        source_surface_text=source_surface_text,
        target_surface_text=target_surface_text,
        source_lemmas=source_surface_text.lower().split(),
        target_lemmas=target_lemmas,
    )


def _candidate(
    *,
    candidate_id: str,
    candidate_type: str,
    source_unit_ids: list[str],
    target_unit_ids: list[str],
    source_surface_text: str,
    target_surface_text: str,
    target_lemmas: list[str],
    source_span: tuple[int, int],
    target_span: tuple[int, int] | None = None,
    confidence: float = 0.9,
    child_alignment_artifact: AlignmentArtifact | None = None,
) -> AlignmentCandidate:
    target_start, target_end = target_span or (0, len(target_surface_text))
    return AlignmentCandidate(
        candidate_id=candidate_id,
        candidate_type=candidate_type,  # type: ignore[arg-type]
        source_unit_ids=source_unit_ids,
        target_unit_ids=target_unit_ids,
        source_span=CharacterSpan(char_start=source_span[0], char_end=source_span[1]),
        target_span=CharacterSpan(char_start=target_start, char_end=target_end),
        alignment_confidence=confidence,
        score_components={"embedding_similarity": confidence},
        source_surface_text=source_surface_text,
        target_surface_text=target_surface_text,
        source_lemmas=source_surface_text.lower().split(),
        target_lemmas=target_lemmas,
        child_alignment_artifact=child_alignment_artifact,
    )


def test_minimal_hybridization_plan_example_loads_into_model() -> None:
    with (EXAMPLES_DIR / "minimal_hybridization_plan.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model = HybridizationPlan.model_validate(payload)

    assert model.source_lang == "pl"
    assert model.selected_candidates[0].selection_mode == "budget"
    assert model.unit_decisions[0].selected_candidate_ids == ["cand_intro_001"]


def test_linear_curve_cumulative_matches_analytic_example() -> None:
    curve = LinearInstantCurve(start=0.0, end=1.0)

    assert curve.evaluate(1.0) == 1.0
    assert curve.cumulative(1.0) == 0.5
    assert curve.cumulative(0.5) == 0.125


def test_power_curve_cumulative_matches_analytic_example() -> None:
    curve = PowerInstantCurve(exponent=2.0, scale=1.0, offset=0.0)

    assert curve.evaluate(1.0) == 1.0
    assert curve.cumulative(1.0) == 1.0 / 3.0
    assert curve.cumulative(0.5) == 0.5**3 / 3.0


def test_sigmoid_curve_cumulative_is_analytic_and_monotone() -> None:
    curve = SigmoidInstantCurve(floor=0.0, ceiling=1.0, midpoint=0.5, steepness=8.0)

    assert 0.0 < curve.evaluate(0.0) < curve.evaluate(0.5) < curve.evaluate(1.0) < 1.0
    assert 0.0 < curve.cumulative(0.25) < curve.cumulative(0.5) < curve.cumulative(1.0) < 1.0


def test_piecewise_linear_curve_cumulative_is_raw_area_not_normalized() -> None:
    curve = PiecewiseLinearInstantCurve(
        points=[
            (0.0, 0.0),
            (1.0, 1.0),
        ]
    )

    assert curve.evaluate(1.0) == 1.0
    assert curve.cumulative(1.0) == 0.5


def test_build_hybridization_plan_selects_budget_then_free_candidates() -> None:
    alignment = AlignmentRunArtifact(
        artifact_id="fixture-alignment",
        source_lang="pl",
        target_lang="cs",
        alignment_level="paragraph",
        source_snapshot_id="source",
        target_snapshot_id="target",
        chapter_alignments=[
            AlignmentArtifact(
                artifact_id="chapter-001",
                source_lang="pl",
                target_lang="cs",
                alignment_level="paragraph",
                source_parent_unit_id="source-ch-001",
                target_parent_unit_id="target-ch-001",
                candidates=[
                    _paragraph_candidate(
                        candidate_id="cand_budget",
                        source_unit_id="source-p-0001",
                        target_unit_id="target-p-0001",
                        source_surface_text="Ala ma kota",
                        target_surface_text="Ala ma kocku",
                        target_lemmas=["ala", "mít", "kočka"],
                    ),
                    _paragraph_candidate(
                        candidate_id="cand_free",
                        source_unit_id="source-p-0002",
                        target_unit_id="target-p-0002",
                        source_surface_text="Kot wraca",
                        target_surface_text="Kočka se vrací",
                        target_lemmas=["kočka"],
                    ),
                ],
            )
        ],
    )
    config = HybridizationRunnerConfig(
        instant_curve=PiecewiseLinearInstantCurve(
            points=[
                (0.0, 1.0),
                (1.0, 1.0),
            ]
        ),
        min_alignment_confidence={
            "paragraph": 0.7,
            "sentence": 0.7,
            "span": 0.7,
            "token": 0.7,
        },
        require_all_lemmas_familiar_for_free=True,
    )

    plan = build_hybridization_plan(alignment, config=config)

    assert [candidate.candidate_id for candidate in plan.selected_candidates] == [
        "cand_budget",
        "cand_free",
    ]
    assert [candidate.selection_mode for candidate in plan.selected_candidates] == [
        "budget",
        "free",
    ]
    assert plan.unit_decisions[0].selected_candidate_ids == ["cand_budget"]
    assert plan.unit_decisions[0].budget_candidate_ids == ["cand_budget"]
    assert plan.unit_decisions[1].selected_candidate_ids == ["cand_free"]
    assert plan.unit_decisions[1].free_candidate_ids == ["cand_free"]
    assert plan.unit_decisions[1].budget_candidate_ids == []
    assert plan.curve_trace[-1].H_actual == 1.0
    assert plan.curve_trace[-1].G_target == 1.0
    assert plan.selected_candidates[0].new_target_lemmas == ["ala", "mít", "kočka"]
    assert plan.selected_candidates[1].new_target_lemmas == []
    assert plan.selected_candidates[0].covered_source_positions
    assert plan.selected_candidates[1].covered_source_positions


def test_build_hybridization_plan_considers_nested_candidates_within_paragraph_unit() -> None:
    token_candidate = _candidate(
        candidate_id="cand_token",
        candidate_type="token",
        source_unit_ids=["source-p-0001-s-0001-t-0002"],
        target_unit_ids=["target-p-0001-s-0001-t-0002"],
        source_surface_text="ef",
        target_surface_text="EF",
        target_lemmas=["ef"],
        source_span=(6, 8),
        confidence=0.95,
    )
    span_candidate = _candidate(
        candidate_id="cand_span",
        candidate_type="span",
        source_unit_ids=["source-p-0001-s-0001-sp-0001"],
        target_unit_ids=["target-p-0001-s-0001-sp-0001"],
        source_surface_text="abcdef",
        target_surface_text="ABCDEF",
        target_lemmas=["abc"],
        source_span=(0, 6),
        confidence=0.94,
        child_alignment_artifact=AlignmentArtifact(
            artifact_id="token-artifact",
            source_lang="pl",
            target_lang="cs",
            alignment_level="token",
            source_parent_unit_id="source-p-0001-s-0001-sp-0001",
            target_parent_unit_id="target-p-0001-s-0001-sp-0001",
            candidates=[token_candidate],
        ),
    )
    sentence_candidate = _candidate(
        candidate_id="cand_sentence",
        candidate_type="sentence",
        source_unit_ids=["source-p-0001-s-0001"],
        target_unit_ids=["target-p-0001-s-0001"],
        source_surface_text="abcdefghijklmnopqrst",
        target_surface_text="ABCDEFGHIJKLMNOPQRST",
        target_lemmas=["sentence"],
        source_span=(0, 20),
        confidence=0.93,
        child_alignment_artifact=AlignmentArtifact(
            artifact_id="span-artifact",
            source_lang="pl",
            target_lang="cs",
            alignment_level="span",
            source_parent_unit_id="source-p-0001-s-0001",
            target_parent_unit_id="target-p-0001-s-0001",
            candidates=[span_candidate],
        ),
    )
    paragraph_candidate = _candidate(
        candidate_id="cand_paragraph_full",
        candidate_type="paragraph",
        source_unit_ids=["source-p-0001"],
        target_unit_ids=["target-p-0001"],
        source_surface_text="abcdefghijklmnopqrst",
        target_surface_text="ABCDEFGHIJKLMNOPQRST",
        target_lemmas=["paragraph"],
        source_span=(0, 20),
        confidence=0.92,
        child_alignment_artifact=AlignmentArtifact(
            artifact_id="sentence-artifact",
            source_lang="pl",
            target_lang="cs",
            alignment_level="sentence",
            source_parent_unit_id="source-p-0001",
            target_parent_unit_id="target-p-0001",
            candidates=[sentence_candidate],
        ),
    )
    second_paragraph = _paragraph_candidate(
        candidate_id="cand_paragraph_2",
        source_unit_id="source-p-0002",
        target_unit_id="target-p-0002",
        source_surface_text="uvwxyzabcdefghijklmn",
        target_surface_text="UVWXYZABCDEFGHIJKLMN",
        target_lemmas=["rest"],
        confidence=0.91,
    )
    alignment = AlignmentRunArtifact(
        artifact_id="fixture-nested",
        source_lang="pl",
        target_lang="cs",
        alignment_level="paragraph",
        source_snapshot_id="source",
        target_snapshot_id="target",
        chapter_alignments=[
            AlignmentArtifact(
                artifact_id="chapter-001",
                source_lang="pl",
                target_lang="cs",
                alignment_level="paragraph",
                source_parent_unit_id="source-ch-001",
                target_parent_unit_id="target-ch-001",
                candidates=[paragraph_candidate, second_paragraph],
            )
        ],
    )
    config = HybridizationRunnerConfig(
        instant_curve=PiecewiseLinearInstantCurve(
            points=[
                (0.0, 0.38),
                (1.0, 0.38),
            ]
        ),
        min_alignment_confidence={
            "paragraph": 0.7,
            "sentence": 0.7,
            "span": 0.7,
            "token": 0.7,
        },
        require_all_lemmas_familiar_for_free=True,
    )

    plan = build_hybridization_plan(alignment, config=config)

    assert plan.unit_decisions[0].source_unit_id == "source-p-0001"
    assert plan.unit_decisions[0].budget_candidate_ids == ["cand_span", "cand_token"]
    assert "cand_paragraph_full" not in plan.unit_decisions[0].selected_candidate_ids
    assert [candidate.candidate_id for candidate in plan.selected_candidates[:2]] == [
        "cand_span",
        "cand_token",
    ]
    assert [candidate.source_unit_id for candidate in plan.selected_candidates[:2]] == [
        "source-p-0001",
        "source-p-0001",
    ]


def test_build_hybridization_plan_uses_configured_budget_ranking_policy() -> None:
    span_candidate_a = _candidate(
        candidate_id="cand_a",
        candidate_type="span",
        source_unit_ids=["source-p-0001-s-0001-sp-0001"],
        target_unit_ids=["target-p-0001-s-0001-sp-0001"],
        source_surface_text="abcdefghij",
        target_surface_text="ABCDEFGHIJ",
        target_lemmas=["span_a"],
        source_span=(0, 10),
        confidence=0.75,
    )
    span_candidate_b = _candidate(
        candidate_id="cand_z",
        candidate_type="span",
        source_unit_ids=["source-p-0001-s-0001-sp-0002"],
        target_unit_ids=["target-p-0001-s-0001-sp-0002"],
        source_surface_text="abcdefghij",
        target_surface_text="ABCDEFGHIJ",
        target_lemmas=["span_b"],
        source_span=(0, 10),
        confidence=0.95,
    )
    paragraph_candidate = _candidate(
        candidate_id="cand_paragraph_full",
        candidate_type="paragraph",
        source_unit_ids=["source-p-0001"],
        target_unit_ids=["target-p-0001"],
        source_surface_text="abcdefghijklmnopqrst",
        target_surface_text="ABCDEFGHIJKLMNOPQRST",
        target_lemmas=["paragraph"],
        source_span=(0, 20),
        confidence=0.65,
        child_alignment_artifact=AlignmentArtifact(
            artifact_id="span-artifact",
            source_lang="pl",
            target_lang="cs",
            alignment_level="span",
            source_parent_unit_id="source-p-0001",
            target_parent_unit_id="target-p-0001",
            candidates=[span_candidate_a, span_candidate_b],
        ),
    )
    second_paragraph = _paragraph_candidate(
        candidate_id="cand_paragraph_2",
        source_unit_id="source-p-0002",
        target_unit_id="target-p-0002",
        source_surface_text="uvwxyzabcdefghijklmn",
        target_surface_text="UVWXYZABCDEFGHIJKLMN",
        target_lemmas=["rest"],
        confidence=0.91,
    )
    alignment = AlignmentRunArtifact(
        artifact_id="fixture-ranking",
        source_lang="pl",
        target_lang="cs",
        alignment_level="paragraph",
        source_snapshot_id="source",
        target_snapshot_id="target",
        chapter_alignments=[
            AlignmentArtifact(
                artifact_id="chapter-001",
                source_lang="pl",
                target_lang="cs",
                alignment_level="paragraph",
                source_parent_unit_id="source-ch-001",
                target_parent_unit_id="target-ch-001",
                candidates=[paragraph_candidate, second_paragraph],
            ),
        ],
    )
    config = HybridizationRunnerConfig(
        instant_curve=PiecewiseLinearInstantCurve(
            points=[
                (0.0, 1.0),
                (1.0, 1.0),
            ]
        ),
        min_alignment_confidence={
            "paragraph": 0.7,
            "sentence": 0.7,
            "span": 0.7,
            "token": 0.7,
        },
        require_all_lemmas_familiar_for_free=True,
        budget_ranking=HybridizationBudgetRankingConfig(
            mode="lexicographic",
            score_components=[
                HybridizationBudgetScoreComponent(name="error_improvement", weight=1.0),
            ],
            tie_breakers=[
                "candidate_id_asc",
                "higher_alignment_confidence",
            ],
        ),
    )

    plan = build_hybridization_plan(alignment, config=config)

    assert plan.selected_candidates[0].candidate_id == "cand_a"
