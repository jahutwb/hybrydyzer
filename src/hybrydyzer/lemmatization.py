"""Lemmatization backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from hybrydyzer.text_analysis import StanzaAnalysisBackend, TextAnalysisBackend


@dataclass(frozen=True)
class LemmatisedToken:
    surface: str
    lemma: str
    pos: str | None = None


class LemmatizerBackend(Protocol):
    def lemmatise(self, lang: str, text: str) -> list[LemmatisedToken]: ...


class StanzaLemmatizerBackend:
    def __init__(
        self,
        use_gpu: bool = True,
        analysis_backend: TextAnalysisBackend | None = None,
    ) -> None:
        self._analysis_backend = analysis_backend or StanzaAnalysisBackend(use_gpu=use_gpu)

    def lemmatise(self, lang: str, text: str) -> list[LemmatisedToken]:
        analysis = self._analysis_backend.analyze(lang, text)
        return [
            LemmatisedToken(
                surface=token.surface,
                lemma=token.lemma,
                pos=token.pos,
            )
            for token in analysis.tokens
        ]

    def prepare_texts(self, lang: str, texts: list[str]) -> None:
        prepare_texts = getattr(self._analysis_backend, "prepare_texts", None)
        if callable(prepare_texts):
            prepare_texts(lang, texts)
