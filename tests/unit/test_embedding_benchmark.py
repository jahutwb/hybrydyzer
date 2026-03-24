from __future__ import annotations

from hybrydyzer.alignment.benchmark import (
    ParagraphPairBenchmarkExample,
    evaluate_paragraph_pair_benchmark,
)
from hybrydyzer.alignment.embeddings import EmbeddingBackend


class FakeEmbeddingBackend(EmbeddingBackend):
    def __init__(self, scores: dict[tuple[str, str], float]) -> None:
        self._scores = scores

    @property
    def model_id(self) -> str:
        return "fake-backend"

    def similarity(self, source_text: str, target_text: str) -> float:
        return self._scores[(source_text, target_text)]


def test_evaluate_paragraph_pair_benchmark_prefers_true_pair() -> None:
    examples = [
        ParagraphPairBenchmarkExample(
            example_id="ex-1",
            chapter_index=1,
            source_paragraph_id="s1",
            target_paragraph_id="t1",
            source_text="source one",
            target_text="target one",
            negative_target_texts=["target wrong a", "target wrong b"],
        )
    ]
    backend = FakeEmbeddingBackend(
        {
            ("source one", "target one"): 0.95,
            ("source one", "target wrong a"): 0.52,
            ("source one", "target wrong b"): 0.10,
        }
    )

    result = evaluate_paragraph_pair_benchmark(examples, backend)

    assert result.model_id == "fake-backend"
    assert result.top1_accuracy == 1.0
    assert result.mean_reciprocal_rank == 1.0
    assert result.examples[0].positive_rank == 1


def test_evaluate_paragraph_pair_benchmark_tracks_non_top1_rank() -> None:
    examples = [
        ParagraphPairBenchmarkExample(
            example_id="ex-1",
            chapter_index=29,
            source_paragraph_id="s393",
            target_paragraph_id="t314",
            source_text="source end",
            target_text="target end",
            negative_target_texts=["target near but wrong", "target far wrong"],
        )
    ]
    backend = FakeEmbeddingBackend(
        {
            ("source end", "target end"): 0.75,
            ("source end", "target near but wrong"): 0.82,
            ("source end", "target far wrong"): 0.10,
        }
    )

    result = evaluate_paragraph_pair_benchmark(examples, backend)

    assert result.top1_accuracy == 0.0
    assert result.mean_reciprocal_rank == 0.5
    assert result.examples[0].positive_rank == 2
