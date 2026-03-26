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
    HybridizationRunnerConfig,
    PiecewiseLinearInstantCurve,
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


def test_minimal_hybridization_plan_example_loads_into_model() -> None:
    with (EXAMPLES_DIR / "minimal_hybridization_plan.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    model = HybridizationPlan.model_validate(payload)

    assert model.source_lang == "pl"
    assert model.selected_candidates[0].selection_mode == "budget"
    assert model.unit_decisions[0].selected_candidate_ids == ["cand_intro_001"]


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
