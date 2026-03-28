"""Pydantic contracts for hybridization plans and minimal runner config."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from .common import StrictModel


class PlanSourceSpan(StrictModel):
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    surface: str


class CurveTracePoint(StrictModel):
    x: float = Field(ge=0.0, le=1.0)
    g_local: float = Field(ge=0.0)
    G_target: float = Field(ge=0.0, le=1.0)
    H_actual: float = Field(ge=0.0, le=1.0)
    error: float = Field(ge=0.0)


class UnitDecision(StrictModel):
    source_unit_id: str
    source_unit_ids: list[str] = Field(default_factory=list)
    parent_unit_id: str | None = None
    x_end: float = Field(ge=0.0, le=1.0)
    g_local: float
    G_target: float
    H_before: float
    H_after: float
    error_before: float
    error_after: float
    selected_candidate_ids: list[str]
    free_candidate_ids: list[str] = Field(default_factory=list)
    budget_candidate_ids: list[str] = Field(default_factory=list)


class SelectedCandidate(StrictModel):
    candidate_id: str
    source_unit_id: str
    source_unit_ids: list[str] = Field(default_factory=list)
    parent_unit_id: str | None = None
    candidate_type: Literal["token", "span", "sentence", "paragraph"]
    selection_mode: Literal["free", "budget"]
    application_order: int = Field(ge=0)
    source_span: PlanSourceSpan
    covered_source_positions: list[str | int] = Field(default_factory=list)
    target_surface_text: str
    target_lemmas: list[str] = Field(default_factory=list)
    alignment_confidence: float = Field(ge=0.0)
    new_target_lemmas: list[str] = Field(default_factory=list)


class IntroAnnotation(StrictModel):
    intro_id: str
    candidate_id: str
    source_unit_id: str
    note_id: str | None = None
    target_lemma: str
    target_surface_form: str | None = None
    token_index_in_target: int | None = Field(default=None, ge=0)
    char_span_in_target: dict[str, int]
    is_intro: bool = True


class LemmaIndexEntry(StrictModel):
    target_lemma: str
    headword_target_display: str
    headword_source_display: str
    display_sort_key: str | None = None
    first_candidate_id: str
    first_source_unit_id: str
    first_note_id: str | None = None


class HybridizationPlan(StrictModel):
    metadata: dict[str, Any]
    source_lang: str
    target_lang: str
    curve_trace: list[CurveTracePoint]
    unit_decisions: list[UnitDecision]
    selected_candidates: list[SelectedCandidate]
    intro_annotations: list[IntroAnnotation]
    lemma_index: list[LemmaIndexEntry]


class PiecewiseLinearInstantCurve(StrictModel):
    type: Literal["piecewise_linear"] = "piecewise_linear"
    points: list[tuple[float, float]]

    @field_validator("points")
    @classmethod
    def _validate_points(cls, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(points) < 2:
            msg = "Piecewise linear curve requires at least two control points"
            raise ValueError(msg)
        previous_x = -1.0
        for x_value, y_value in points:
            if not 0.0 <= x_value <= 1.0:
                msg = f"Curve x must be in [0, 1], got {x_value}"
                raise ValueError(msg)
            if y_value < 0.0:
                msg = f"Curve y must be non-negative, got {y_value}"
                raise ValueError(msg)
            if x_value <= previous_x:
                msg = "Curve control points must be strictly increasing on x"
                raise ValueError(msg)
            previous_x = x_value
        return points

    def evaluate(self, x_value: float) -> float:
        if x_value <= self.points[0][0]:
            return self.points[0][1]
        if x_value >= self.points[-1][0]:
            return self.points[-1][1]
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:], strict=True):
            if x0 <= x_value <= x1:
                if x1 == x0:
                    return y1
                ratio = (x_value - x0) / (x1 - x0)
                return y0 + ratio * (y1 - y0)
        return self.points[-1][1]

    def cumulative(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        return self._integral_raw(clamped_x)

    def _integral_raw(self, x_value: float) -> float:
        area = 0.0
        remaining_x = x_value
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:], strict=True):
            if remaining_x <= x0:
                break
            segment_end = min(remaining_x, x1)
            if segment_end <= x0:
                continue
            y_end = y0 + ((segment_end - x0) / (x1 - x0)) * (y1 - y0)
            area += (y0 + y_end) * (segment_end - x0) / 2.0
            if remaining_x <= x1:
                break
        return area


class LinearInstantCurve(StrictModel):
    type: Literal["linear"] = "linear"
    start: float = Field(ge=0.0, le=1.0)
    end: float = Field(ge=0.0, le=1.0)

    def evaluate(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        return self.start + (self.end - self.start) * clamped_x

    def cumulative(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        return self.start * clamped_x + (self.end - self.start) * (clamped_x**2) / 2.0


class PowerInstantCurve(StrictModel):
    type: Literal["power"] = "power"
    exponent: float = Field(gt=0.0)
    scale: float = Field(default=1.0, ge=0.0, le=1.0)
    offset: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_range(self) -> "PowerInstantCurve":
        if self.offset + self.scale > 1.0:
            msg = "Power instant curve requires offset + scale <= 1.0"
            raise ValueError(msg)
        return self

    def evaluate(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        return self.offset + self.scale * (clamped_x**self.exponent)

    def cumulative(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        return self.offset * clamped_x + self.scale * (clamped_x ** (self.exponent + 1.0)) / (
            self.exponent + 1.0
        )


class SigmoidInstantCurve(StrictModel):
    type: Literal["sigmoid"] = "sigmoid"
    floor: float = Field(default=0.0, ge=0.0, le=1.0)
    ceiling: float = Field(default=1.0, ge=0.0, le=1.0)
    midpoint: float = Field(default=0.5, ge=0.0, le=1.0)
    steepness: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SigmoidInstantCurve":
        if self.floor > self.ceiling:
            msg = "Sigmoid instant curve requires floor <= ceiling"
            raise ValueError(msg)
        return self

    def evaluate(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        logistic = 1.0 / (1.0 + math.exp(-self.steepness * (clamped_x - self.midpoint)))
        return self.floor + (self.ceiling - self.floor) * logistic

    def cumulative(self, x_value: float) -> float:
        clamped_x = min(max(x_value, 0.0), 1.0)
        amplitude = self.ceiling - self.floor
        return self.floor * clamped_x + amplitude * (
            self._primitive_logistic(clamped_x) - self._primitive_logistic(0.0)
        )

    def _primitive_logistic(self, x_value: float) -> float:
        return x_value + math.log1p(math.exp(-self.steepness * (x_value - self.midpoint))) / self.steepness


InstantCurve = PiecewiseLinearInstantCurve | LinearInstantCurve | PowerInstantCurve | SigmoidInstantCurve


class HybridizationRunnerConfig(StrictModel):
    instant_curve: InstantCurve
    min_alignment_confidence: dict[str, float]
    require_all_lemmas_familiar_for_free: bool = True
    budget_ranking: HybridizationBudgetRankingConfig | None = None

    @model_validator(mode="after")
    def _validate_threshold_keys(self) -> "HybridizationRunnerConfig":
        required_levels = {"paragraph", "sentence", "span", "token"}
        missing = required_levels.difference(self.min_alignment_confidence)
        if missing:
            msg = f"Missing min_alignment_confidence thresholds for: {sorted(missing)}"
            raise ValueError(msg)
        return self


class HybridizationBudgetScoreComponent(StrictModel):
    name: Literal["error_improvement", "alignment_confidence", "marginal_gain", "novelty_bonus"]
    weight: float = 1.0


class HybridizationBudgetRankingConfig(StrictModel):
    mode: Literal["weighted_sum", "lexicographic"] = "weighted_sum"
    score_components: list[HybridizationBudgetScoreComponent]
    tie_breakers: list[
        Literal[
            "higher_alignment_confidence",
            "higher_marginal_gain",
            "higher_novelty_bonus",
            "earlier_source_start",
            "longer_source_span",
            "candidate_id_asc",
        ]
    ] = Field(default_factory=list)

    @field_validator("score_components")
    @classmethod
    def _validate_score_components(
        cls,
        score_components: list[HybridizationBudgetScoreComponent],
    ) -> list[HybridizationBudgetScoreComponent]:
        if not score_components:
            msg = "Budget ranking requires at least one score component"
            raise ValueError(msg)
        return score_components


class HybridizationFreeSelectionConfig(StrictModel):
    enabled: bool = True
    require_all_lemmas_familiar: bool = True
    prefer_larger_candidate_on_full_containment: bool = True
    report_partial_overlap_cases: bool = True


class HybridizationBudgetSelectionConfig(StrictModel):
    enabled: bool = True
    iterative: bool = True
    only_if_error_improves: bool = True
    stop_when_no_candidate_reduces_error: bool = True
    ranking: HybridizationBudgetRankingConfig


class HybridizationSelectionPolicyConfig(StrictModel):
    free: HybridizationFreeSelectionConfig
    budget: HybridizationBudgetSelectionConfig


class HybridizationCurveConfig(StrictModel):
    mode: Literal["derived_from_instant_curve"] = "derived_from_instant_curve"
    instant_curve: InstantCurve


class HybridizationThresholdsConfig(StrictModel):
    min_alignment_confidence: dict[str, float]


class HybridizationConfig(StrictModel):
    version: int = Field(ge=1)
    source_lang: str
    target_lang: str
    reader_model_id: str
    target_curve: HybridizationCurveConfig
    selection_policy: HybridizationSelectionPolicyConfig
    thresholds: HybridizationThresholdsConfig

    @model_validator(mode="after")
    def _validate_curve_endpoint(self) -> "HybridizationConfig":
        final_g = self.target_curve.instant_curve.evaluate(1.0)
        if abs(final_g - 1.0) > 1e-9:
            msg = "Hybridization config requires g(1) = 1.0 for the configured instant curve"
            raise ValueError(msg)
        return self

    def to_runner_config(self) -> HybridizationRunnerConfig:
        return HybridizationRunnerConfig(
            instant_curve=self.target_curve.instant_curve,
            min_alignment_confidence=self.thresholds.min_alignment_confidence,
            require_all_lemmas_familiar_for_free=self.selection_policy.free.require_all_lemmas_familiar,
            budget_ranking=self.selection_policy.budget.ranking,
        )
