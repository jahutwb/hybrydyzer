from __future__ import annotations

import numpy as np

from hybrydyzer.alignment.embeddings import SentenceTransformerEmbeddingBackend


class FakeSentenceTransformerModel:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def encode(self, texts, normalize_embeddings: bool = True):
        self.calls.append(texts)
        if isinstance(texts, str):
            return np.array([1.0, 0.0], dtype=float)
        return np.array([[1.0, 0.0] for _ in texts], dtype=float)


def _build_backend() -> SentenceTransformerEmbeddingBackend:
    backend = object.__new__(SentenceTransformerEmbeddingBackend)
    object.__setattr__(backend, "model_name", "intfloat/multilingual-e5-base")
    object.__setattr__(backend, "query_prefix", "query: ")
    object.__setattr__(backend, "document_prefix", "passage: ")
    object.__setattr__(backend, "device", "cpu")
    object.__setattr__(backend, "_device", "cpu")
    object.__setattr__(backend, "_model", FakeSentenceTransformerModel())
    object.__setattr__(backend, "_embedding_cache", {})
    return backend


def test_prepare_texts_warms_prefixed_cache_entries_for_e5_style_models() -> None:
    backend = _build_backend()

    backend.prepare_texts(["Ala ma kota"])

    assert "query: Ala ma kota" in backend._embedding_cache
    assert "passage: Ala ma kota" in backend._embedding_cache
    assert backend._model.calls == [["query: Ala ma kota", "passage: Ala ma kota"]]


def test_similarity_uses_prefixed_cache_without_reencoding() -> None:
    backend = _build_backend()

    backend.prepare_texts(["Ala ma kota", "Alena ma kocku"])
    score = backend.similarity("Ala ma kota", "Alena ma kocku")

    assert score == 1.0
    assert len(backend._model.calls) == 1
