"""Embedding adapters used by alignment experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any
from typing import Protocol


class EmbeddingBackend(Protocol):
    @property
    def model_id(self) -> str: ...

    def similarity(self, source_text: str, target_text: str) -> float: ...

    def prepare_texts(self, texts: list[str]) -> None: ...


@dataclass(frozen=True)
class SentenceTransformerEmbeddingBackend:
    model_name: str
    query_prefix: str = ""
    document_prefix: str = ""
    device: str | None = None

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            import torch
        except ImportError as exc:  # pragma: no cover - exercised only when dependency missing
            msg = (
                "sentence-transformers is required for real embedding benchmarks; "
                "install project extras or pip install sentence-transformers"
            )
            raise RuntimeError(msg) from exc
        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        object.__setattr__(self, "_device", resolved_device)
        object.__setattr__(self, "_model", SentenceTransformer(self.model_name, device=resolved_device))
        object.__setattr__(self, "_embedding_cache", {})

    @property
    def model_id(self) -> str:
        return self.model_name

    def similarity(self, source_text: str, target_text: str) -> float:
        source_embedding = self._encode_cached(self.query_prefix + source_text)
        target_embedding = self._encode_cached(self.document_prefix + target_text)
        return float(source_embedding @ target_embedding)

    def prepare_texts(self, texts: list[str]) -> None:
        prefixed_texts: list[str] = []
        for text in dict.fromkeys(texts):
            prefixed_texts.append(self.query_prefix + text)
            prefixed_texts.append(self.document_prefix + text)

        uncached = [text for text in dict.fromkeys(prefixed_texts) if text not in self._embedding_cache]
        if not uncached:
            return
        embeddings = self._model.encode(uncached, normalize_embeddings=True)
        for text, embedding in zip(uncached, embeddings, strict=True):
            self._embedding_cache[text] = embedding

    def _encode_cached(self, text: str) -> Any:
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached
        embedding = self._model.encode(text, normalize_embeddings=True)
        self._embedding_cache[text] = embedding
        return embedding


def build_embedding_backend(model_name: str) -> EmbeddingBackend:
    """Build an embedding backend with model-specific prompt formatting."""

    if model_name.startswith("intfloat/multilingual-e5"):
        return SentenceTransformerEmbeddingBackend(
            model_name=model_name,
            query_prefix="query: ",
            document_prefix="passage: ",
        )
    return SentenceTransformerEmbeddingBackend(model_name=model_name)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity for plain Python vectors."""

    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        msg = "Cosine similarity is undefined for zero vectors"
        raise ValueError(msg)
    return numerator / (left_norm * right_norm)
