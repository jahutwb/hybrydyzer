"""Minimal hybridization runner operating on the source-axis alignment artifact."""

from __future__ import annotations

from dataclasses import dataclass

from hybrydyzer.models.alignment import AlignmentCandidate, AlignmentRunArtifact
from hybrydyzer.models.hybridization import (
    CurveTracePoint,
    HybridizationPlan,
    HybridizationRunnerConfig,
    PlanSourceSpan,
    SelectedCandidate,
    UnitDecision,
)


@dataclass(frozen=True)
class _ExecutionUnit:
    unit_id: str
    source_unit_ids: list[str]
    parent_unit_id: str
    candidate: AlignmentCandidate
    source_length: int
    covered_positions: list[str]


def build_hybridization_plan(
    alignment_artifact: AlignmentRunArtifact,
    *,
    config: HybridizationRunnerConfig,
    familiar_target_lemmas: set[str] | None = None,
) -> HybridizationPlan:
    execution_units = _extract_execution_units(alignment_artifact)
    total_source_measure = sum(unit.source_length for unit in execution_units)
    if total_source_measure <= 0:
        msg = "Alignment artifact does not contain any measurable source coverage for hybridization"
        raise ValueError(msg)

    covered_source: set[str] = set()
    familiar = set(familiar_target_lemmas or set())
    selected_candidates: list[SelectedCandidate] = []
    unit_decisions: list[UnitDecision] = []
    curve_trace: list[CurveTracePoint] = []
    application_order = 1
    consumed_source_measure = 0

    for unit in execution_units:
        consumed_source_measure += unit.source_length
        x_end = consumed_source_measure / total_source_measure
        g_local = config.instant_curve.evaluate(x_end)
        G_target = config.instant_curve.cumulative(x_end)
        H_before = len(covered_source) / total_source_measure
        error_before = abs(H_before - G_target)

        free_candidate_ids: list[str] = []
        budget_candidate_ids: list[str] = []
        accepted_ids: list[str] = []

        if _candidate_is_eligible(unit.candidate, config=config):
            candidate_lemmas = _normalize_lemmas(unit.candidate.target_lemmas)
            marginal_gain = _marginal_gain(covered_source, unit.covered_positions)
            if marginal_gain > 0 and _candidate_is_free(candidate_lemmas, familiar, config=config):
                selected_candidates.append(
                    _select_candidate(
                        unit,
                        selection_mode="free",
                        application_order=application_order,
                        familiar=familiar,
                    )
                )
                application_order += 1
                accepted_ids.append(unit.candidate.candidate_id)
                free_candidate_ids.append(unit.candidate.candidate_id)
                covered_source.update(unit.covered_positions)
                familiar.update(candidate_lemmas)

        H_after_free = len(covered_source) / total_source_measure
        if not free_candidate_ids or H_after_free <= G_target:
            candidate_error_after = abs((len(covered_source | set(unit.covered_positions)) / total_source_measure) - G_target)
            if (
                _candidate_is_eligible(unit.candidate, config=config)
                and unit.candidate.candidate_id not in accepted_ids
                and _marginal_gain(covered_source, unit.covered_positions) > 0
                and candidate_error_after < abs(H_after_free - G_target)
            ):
                selected_candidates.append(
                    _select_candidate(
                        unit,
                        selection_mode="budget",
                        application_order=application_order,
                        familiar=familiar,
                    )
                )
                application_order += 1
                accepted_ids.append(unit.candidate.candidate_id)
                budget_candidate_ids.append(unit.candidate.candidate_id)
                covered_source.update(unit.covered_positions)
                familiar.update(_normalize_lemmas(unit.candidate.target_lemmas))

        H_after = len(covered_source) / total_source_measure
        error_after = abs(H_after - G_target)
        unit_decisions.append(
            UnitDecision(
                source_unit_id=unit.unit_id,
                source_unit_ids=list(unit.source_unit_ids),
                parent_unit_id=unit.parent_unit_id,
                x_end=x_end,
                g_local=g_local,
                G_target=G_target,
                H_before=H_before,
                H_after=H_after,
                error_before=error_before,
                error_after=error_after,
                selected_candidate_ids=accepted_ids,
                free_candidate_ids=free_candidate_ids,
                budget_candidate_ids=budget_candidate_ids,
            )
        )
        curve_trace.append(
            CurveTracePoint(
                x=x_end,
                g_local=g_local,
                G_target=G_target,
                H_actual=H_after,
                error=error_after,
            )
        )

    return HybridizationPlan(
        metadata={
            "alignment_artifact_id": alignment_artifact.artifact_id,
            "selection_stage": "initial_paragraph_hybridization",
        },
        source_lang=alignment_artifact.source_lang,
        target_lang=alignment_artifact.target_lang,
        curve_trace=curve_trace,
        unit_decisions=unit_decisions,
        selected_candidates=selected_candidates,
        intro_annotations=[],
        lemma_index=[],
    )


def _extract_execution_units(alignment_artifact: AlignmentRunArtifact) -> list[_ExecutionUnit]:
    execution_units: list[_ExecutionUnit] = []
    for chapter_alignment in alignment_artifact.chapter_alignments:
        for candidate in chapter_alignment.candidates:
            execution_unit_id = _build_execution_unit_id(candidate.source_unit_ids)
            covered_positions = [
                f"{execution_unit_id}:{position}"
                for position in range(candidate.source_span.char_start, candidate.source_span.char_end)
            ]
            execution_units.append(
                _ExecutionUnit(
                    unit_id=execution_unit_id,
                    source_unit_ids=list(candidate.source_unit_ids),
                    parent_unit_id=chapter_alignment.source_parent_unit_id,
                    candidate=candidate,
                    source_length=max(candidate.source_span.char_end - candidate.source_span.char_start, 1),
                    covered_positions=covered_positions,
                )
            )
    execution_units.sort(key=lambda unit: unit.source_unit_ids)
    return execution_units


def _build_execution_unit_id(source_unit_ids: list[str]) -> str:
    if not source_unit_ids:
        msg = "Alignment candidate must expose at least one source unit id"
        raise ValueError(msg)
    if len(source_unit_ids) == 1:
        return source_unit_ids[0]
    return "__group__" + "__".join(source_unit_ids)


def _candidate_is_eligible(
    candidate: AlignmentCandidate,
    *,
    config: HybridizationRunnerConfig,
) -> bool:
    threshold = config.min_alignment_confidence[candidate.candidate_type]
    return candidate.alignment_confidence >= threshold


def _candidate_is_free(
    target_lemmas: list[str],
    familiar: set[str],
    *,
    config: HybridizationRunnerConfig,
) -> bool:
    if not target_lemmas:
        return False
    if config.require_all_lemmas_familiar_for_free:
        return all(lemma in familiar for lemma in target_lemmas)
    familiar_count = sum(1 for lemma in target_lemmas if lemma in familiar)
    return familiar_count == len(target_lemmas)


def _marginal_gain(covered_source: set[str], covered_positions: list[str]) -> int:
    return len(set(covered_positions).difference(covered_source))


def _normalize_lemmas(lemmas: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for lemma in lemmas:
        stripped = lemma.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        normalized.append(stripped)
    return normalized


def _select_candidate(
    unit: _ExecutionUnit,
    *,
    selection_mode: str,
    application_order: int,
    familiar: set[str],
) -> SelectedCandidate:
    target_lemmas = _normalize_lemmas(unit.candidate.target_lemmas)
    new_target_lemmas = [lemma for lemma in target_lemmas if lemma not in familiar]
    return SelectedCandidate(
        candidate_id=unit.candidate.candidate_id,
        source_unit_id=unit.unit_id,
        source_unit_ids=list(unit.source_unit_ids),
        parent_unit_id=unit.parent_unit_id,
        candidate_type=unit.candidate.candidate_type,
        selection_mode=selection_mode,  # type: ignore[arg-type]
        application_order=application_order,
        source_span=PlanSourceSpan(
            start_char=unit.candidate.source_span.char_start,
            end_char=unit.candidate.source_span.char_end,
            surface=unit.candidate.source_surface_text,
        ),
        covered_source_positions=list(unit.covered_positions),
        target_surface_text=unit.candidate.target_surface_text,
        target_lemmas=target_lemmas,
        alignment_confidence=unit.candidate.alignment_confidence,
        new_target_lemmas=new_target_lemmas,
    )
