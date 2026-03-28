"""Hybridization runner operating on paragraph source-axis units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, AlignmentRunArtifact
from hybrydyzer.models.hybridization import (
    HybridizationBudgetRankingConfig,
    CurveTracePoint,
    HybridizationPlan,
    HybridizationRunnerConfig,
    PlanSourceSpan,
    SelectedCandidate,
    UnitDecision,
)


@dataclass(frozen=True)
class _UnitCandidate:
    unit_id: str
    source_unit_ids: list[str]
    parent_unit_id: str
    candidate: AlignmentCandidate
    absolute_start: int
    absolute_end: int
    covered_positions: list[str]

    @property
    def source_length(self) -> int:
        return max(self.absolute_end - self.absolute_start, 1)


@dataclass(frozen=True)
class _ExecutionUnit:
    unit_id: str
    source_unit_ids: list[str]
    parent_unit_id: str
    source_length: int
    candidates: list[_UnitCandidate]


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

        eligible_candidates = [
            candidate for candidate in unit.candidates if _candidate_is_eligible(candidate.candidate, config=config)
        ]

        free_selected = _select_free_candidates(
            eligible_candidates,
            covered_source=covered_source,
            familiar=familiar,
            config=config,
        )
        free_candidate_ids: list[str] = []
        budget_candidate_ids: list[str] = []
        accepted_ids: list[str] = []

        for candidate in free_selected:
            selected_candidates.append(
                _select_candidate(
                    candidate,
                    selection_mode="free",
                    application_order=application_order,
                    familiar=familiar,
                )
            )
            application_order += 1
            free_candidate_ids.append(candidate.candidate.candidate_id)
            accepted_ids.append(candidate.candidate.candidate_id)
            covered_source.update(candidate.covered_positions)
            familiar.update(_normalize_lemmas(candidate.candidate.target_lemmas))

        H_after_free = len(covered_source) / total_source_measure
        if H_after_free <= G_target:
            while True:
                best_candidate = _select_best_budget_candidate(
                    eligible_candidates,
                    already_selected_ids=set(accepted_ids),
                    covered_source=covered_source,
                    familiar=familiar,
                    G_target=G_target,
                    total_source_measure=total_source_measure,
                    config=config,
                )
                if best_candidate is None:
                    break
                selected_candidates.append(
                    _select_candidate(
                        best_candidate,
                        selection_mode="budget",
                        application_order=application_order,
                        familiar=familiar,
                    )
                )
                application_order += 1
                budget_candidate_ids.append(best_candidate.candidate.candidate_id)
                accepted_ids.append(best_candidate.candidate.candidate_id)
                covered_source.update(best_candidate.covered_positions)
                familiar.update(_normalize_lemmas(best_candidate.candidate.target_lemmas))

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
            "selection_stage": "paragraph_unit_hybridization",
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
            unit_id = _build_execution_unit_id(candidate.source_unit_ids)
            unit_length = max(candidate.source_span.char_end - candidate.source_span.char_start, 1)
            unit_candidates = _flatten_candidate_tree(
                candidate,
                unit_id=unit_id,
                parent_unit_id=chapter_alignment.source_parent_unit_id,
                absolute_offset=0,
            )
            execution_units.append(
                _ExecutionUnit(
                    unit_id=unit_id,
                    source_unit_ids=list(candidate.source_unit_ids),
                    parent_unit_id=chapter_alignment.source_parent_unit_id,
                    source_length=unit_length,
                    candidates=unit_candidates,
                )
            )
    execution_units.sort(key=lambda unit: unit.source_unit_ids)
    return execution_units


def _flatten_candidate_tree(
    candidate: AlignmentCandidate,
    *,
    unit_id: str,
    parent_unit_id: str,
    absolute_offset: int,
) -> list[_UnitCandidate]:
    absolute_start = absolute_offset + candidate.source_span.char_start
    absolute_end = absolute_offset + candidate.source_span.char_end
    unit_candidate = _UnitCandidate(
        unit_id=unit_id,
        source_unit_ids=list(candidate.source_unit_ids),
        parent_unit_id=parent_unit_id,
        candidate=candidate,
        absolute_start=absolute_start,
        absolute_end=absolute_end,
        covered_positions=[
            f"{unit_id}:{position}" for position in range(absolute_start, max(absolute_end, absolute_start + 1))
        ],
    )
    flattened = [unit_candidate]
    child_artifact = candidate.child_alignment_artifact
    if child_artifact is None:
        return flattened
    for child_candidate in child_artifact.candidates:
        flattened.extend(
            _flatten_candidate_tree(
                child_candidate,
                unit_id=unit_id,
                parent_unit_id=parent_unit_id,
                absolute_offset=absolute_start,
            )
        )
    return flattened


def _build_execution_unit_id(source_unit_ids: list[str]) -> str:
    if not source_unit_ids:
        msg = "Alignment candidate must expose at least one source unit id"
        raise ValueError(msg)
    if len(source_unit_ids) == 1:
        return source_unit_ids[0]
    return "__group__" + "__".join(source_unit_ids)


def _candidate_is_eligible(candidate: AlignmentCandidate, *, config: HybridizationRunnerConfig) -> bool:
    threshold = config.min_alignment_confidence[candidate.candidate_type]
    return candidate.alignment_confidence >= threshold


def _select_free_candidates(
    candidates: list[_UnitCandidate],
    *,
    covered_source: set[str],
    familiar: set[str],
    config: HybridizationRunnerConfig,
) -> list[_UnitCandidate]:
    free_pool = [
        candidate
        for candidate in candidates
        if _marginal_gain(covered_source, candidate.covered_positions) > 0
        and _candidate_is_free(_normalize_lemmas(candidate.candidate.target_lemmas), familiar, config=config)
    ]
    free_pool.sort(
        key=lambda candidate: (
            candidate.absolute_start,
            -candidate.source_length,
            -candidate.candidate.alignment_confidence,
            candidate.candidate.candidate_id,
        )
    )

    accepted: list[_UnitCandidate] = []
    accepted_positions: set[str] = set(covered_source)
    for candidate in free_pool:
        candidate_set = set(candidate.covered_positions)
        if not candidate_set.isdisjoint(accepted_positions):
            continue
        accepted.append(candidate)
        accepted_positions.update(candidate_set)
    return accepted


def _select_best_budget_candidate(
    candidates: list[_UnitCandidate],
    *,
    already_selected_ids: set[str],
    covered_source: set[str],
    familiar: set[str],
    G_target: float,
    total_source_measure: int,
    config: HybridizationRunnerConfig,
) -> _UnitCandidate | None:
    best: _UnitCandidate | None = None
    best_key: tuple[float, ...] | None = None
    current_h = len(covered_source) / total_source_measure
    current_error = abs(current_h - G_target)
    ranking_config = config.budget_ranking or _default_budget_ranking_config()
    for candidate in candidates:
        if candidate.candidate.candidate_id in already_selected_ids:
            continue
        marginal_gain = _marginal_gain(covered_source, candidate.covered_positions)
        if marginal_gain <= 0:
            continue
        candidate_h = (len(covered_source) + marginal_gain) / total_source_measure
        candidate_error = abs(candidate_h - G_target)
        if candidate_error >= current_error:
            continue
        metrics = _compute_budget_metrics(
            candidate,
            familiar=familiar,
            error_improvement=current_error - candidate_error,
            marginal_gain=marginal_gain,
        )
        key = _build_budget_ranking_key(
            metrics,
            candidate,
            ranking_config=ranking_config,
        )
        if best_key is None or key > best_key:
            best_key = key
            best = candidate
    return best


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


def _default_budget_ranking_config() -> HybridizationBudgetRankingConfig:
    return HybridizationBudgetRankingConfig(
        mode="weighted_sum",
        score_components=[
            {"name": "error_improvement", "weight": 0.55},
            {"name": "alignment_confidence", "weight": 0.25},
            {"name": "marginal_gain", "weight": 0.15},
            {"name": "novelty_bonus", "weight": 0.05},
        ],
        tie_breakers=[
            "higher_alignment_confidence",
            "higher_marginal_gain",
            "earlier_source_start",
            "longer_source_span",
            "candidate_id_asc",
        ],
    )


def _compute_budget_metrics(
    candidate: _UnitCandidate,
    *,
    familiar: set[str],
    error_improvement: float,
    marginal_gain: int,
) -> dict[str, float]:
    target_lemmas = _normalize_lemmas(candidate.candidate.target_lemmas)
    new_target_lemmas = [lemma for lemma in target_lemmas if lemma not in familiar]
    novelty_bonus = len(new_target_lemmas) / len(target_lemmas) if target_lemmas else 0.0
    return {
        "error_improvement": error_improvement,
        "alignment_confidence": candidate.candidate.alignment_confidence,
        "marginal_gain": float(marginal_gain),
        "novelty_bonus": novelty_bonus,
    }


def _build_budget_ranking_key(
    metrics: dict[str, float],
    candidate: _UnitCandidate,
    *,
    ranking_config: HybridizationBudgetRankingConfig,
) -> tuple[float, ...]:
    if ranking_config.mode == "weighted_sum":
        weighted_sum = sum(
            metrics[component.name] * component.weight for component in ranking_config.score_components
        )
        return (weighted_sum, *_tie_breaker_values(candidate, metrics, ranking_config.tie_breakers))
    lexical_values = [metrics[component.name] * component.weight for component in ranking_config.score_components]
    return (*lexical_values, *_tie_breaker_values(candidate, metrics, ranking_config.tie_breakers))


def _tie_breaker_values(
    candidate: _UnitCandidate,
    metrics: dict[str, float],
    tie_breakers: list[str],
) -> list[float]:
    values: list[float] = []
    for tie_breaker in tie_breakers:
        if tie_breaker == "higher_alignment_confidence":
            values.append(candidate.candidate.alignment_confidence)
        elif tie_breaker == "higher_marginal_gain":
            values.append(metrics["marginal_gain"])
        elif tie_breaker == "higher_novelty_bonus":
            values.append(metrics["novelty_bonus"])
        elif tie_breaker == "earlier_source_start":
            values.append(-float(candidate.absolute_start))
        elif tie_breaker == "longer_source_span":
            values.append(float(candidate.source_length))
        elif tie_breaker == "candidate_id_asc":
            values.extend([-float(ord(character)) for character in candidate.candidate.candidate_id])
            values.append(0.0)
        else:
            msg = f"Unsupported budget tie breaker: {tie_breaker}"
            raise ValueError(msg)
    return values


def _select_candidate(
    candidate: _UnitCandidate,
    *,
    selection_mode: Literal["free", "budget"],
    application_order: int,
    familiar: set[str],
) -> SelectedCandidate:
    target_lemmas = _normalize_lemmas(candidate.candidate.target_lemmas)
    new_target_lemmas = [lemma for lemma in target_lemmas if lemma not in familiar]
    return SelectedCandidate(
        candidate_id=candidate.candidate.candidate_id,
        source_unit_id=candidate.unit_id,
        source_unit_ids=list(candidate.source_unit_ids),
        parent_unit_id=candidate.parent_unit_id,
        candidate_type=candidate.candidate.candidate_type,
        selection_mode=selection_mode,
        application_order=application_order,
        source_span=PlanSourceSpan(
            start_char=candidate.absolute_start,
            end_char=candidate.absolute_end,
            surface=candidate.candidate.source_surface_text,
        ),
        covered_source_positions=list(candidate.covered_positions),
        target_surface_text=candidate.candidate.target_surface_text,
        target_lemmas=target_lemmas,
        alignment_confidence=candidate.candidate.alignment_confidence,
        new_target_lemmas=new_target_lemmas,
    )
