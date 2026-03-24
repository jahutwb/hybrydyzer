"""Benchmark helpers for choosing cross-lingual embedding models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.models.ingest import Paragraph, ParsedCorpusSnapshot


@dataclass(frozen=True)
class ParagraphPairBenchmarkSpec:
    benchmark_id: str
    source_lang: str
    target_lang: str
    examples: list[dict[str, object]]


@dataclass(frozen=True)
class ParagraphPairBenchmarkExample:
    example_id: str
    chapter_index: int
    source_paragraph_id: str
    target_paragraph_id: str
    source_text: str
    target_text: str
    negative_target_texts: list[str]


@dataclass(frozen=True)
class ParagraphPairBenchmarkExampleResult:
    example_id: str
    positive_rank: int
    positive_score: float
    top_candidate_score: float
    top_candidate_is_positive: bool


@dataclass(frozen=True)
class ParagraphPairBenchmarkResult:
    model_id: str
    example_count: int
    top1_accuracy: float
    mean_reciprocal_rank: float
    examples: list[ParagraphPairBenchmarkExampleResult]


def load_paragraph_pair_benchmark_spec(path: Path) -> ParagraphPairBenchmarkSpec:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return ParagraphPairBenchmarkSpec(
        benchmark_id=payload["benchmark_id"],
        source_lang=payload["source_lang"],
        target_lang=payload["target_lang"],
        examples=payload["examples"],
    )


def build_paragraph_pair_benchmark_examples(
    spec: ParagraphPairBenchmarkSpec,
    source_snapshot: ParsedCorpusSnapshot,
    target_snapshot: ParsedCorpusSnapshot,
    negative_window: int = 2,
) -> list[ParagraphPairBenchmarkExample]:
    target_paragraphs_by_id = _paragraphs_by_id(target_snapshot)
    target_paragraphs_by_chapter = _paragraphs_by_chapter(target_snapshot)
    source_paragraphs_by_id = _paragraphs_by_id(source_snapshot)

    examples: list[ParagraphPairBenchmarkExample] = []
    for raw_example in spec.examples:
        chapter_index = int(raw_example["chapter_index"])
        source_paragraph_id = str(raw_example["source_paragraph_id"])
        target_paragraph_id = str(raw_example["target_paragraph_id"])
        source_paragraph = source_paragraphs_by_id[source_paragraph_id]
        target_paragraph = target_paragraphs_by_id[target_paragraph_id]
        candidate_negatives = []
        chapter_target_paragraphs = target_paragraphs_by_chapter[chapter_index]
        target_position = next(
            index for index, paragraph in enumerate(chapter_target_paragraphs) if paragraph.id == target_paragraph_id
        )
        for offset in range(-negative_window, negative_window + 1):
            if offset == 0:
                continue
            candidate_index = target_position + offset
            if 0 <= candidate_index < len(chapter_target_paragraphs):
                candidate_negatives.append(chapter_target_paragraphs[candidate_index].text)

        examples.append(
            ParagraphPairBenchmarkExample(
                example_id=str(raw_example["example_id"]),
                chapter_index=chapter_index,
                source_paragraph_id=source_paragraph_id,
                target_paragraph_id=target_paragraph_id,
                source_text=source_paragraph.text,
                target_text=target_paragraph.text,
                negative_target_texts=candidate_negatives,
            )
        )
    return examples


def evaluate_paragraph_pair_benchmark(
    examples: list[ParagraphPairBenchmarkExample], backend: EmbeddingBackend
) -> ParagraphPairBenchmarkResult:
    ranked_examples: list[ParagraphPairBenchmarkExampleResult] = []
    reciprocal_ranks: list[float] = []
    top1_hits = 0

    for example in examples:
        candidates = [(example.target_text, True)] + [
            (negative_text, False) for negative_text in example.negative_target_texts
        ]
        scored_candidates = [
            (backend.similarity(example.source_text, target_text), is_positive)
            for target_text, is_positive in candidates
        ]
        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        positive_rank = next(index + 1 for index, (_, is_positive) in enumerate(scored_candidates) if is_positive)
        top_candidate_score, top_candidate_is_positive = scored_candidates[0]
        positive_score = next(score for score, is_positive in scored_candidates if is_positive)

        if positive_rank == 1:
            top1_hits += 1
        reciprocal_ranks.append(1.0 / positive_rank)
        ranked_examples.append(
            ParagraphPairBenchmarkExampleResult(
                example_id=example.example_id,
                positive_rank=positive_rank,
                positive_score=positive_score,
                top_candidate_score=top_candidate_score,
                top_candidate_is_positive=top_candidate_is_positive,
            )
        )

    example_count = len(examples)
    return ParagraphPairBenchmarkResult(
        model_id=backend.model_id,
        example_count=example_count,
        top1_accuracy=top1_hits / example_count,
        mean_reciprocal_rank=sum(reciprocal_ranks) / example_count,
        examples=ranked_examples,
    )


def _paragraphs_by_id(snapshot: ParsedCorpusSnapshot) -> dict[str, Paragraph]:
    return {paragraph.id: paragraph for chapter in snapshot.chapters for paragraph in chapter.paragraphs}


def _paragraphs_by_chapter(snapshot: ParsedCorpusSnapshot) -> dict[int, list[Paragraph]]:
    return {chapter.index: chapter.paragraphs for chapter in snapshot.chapters}
