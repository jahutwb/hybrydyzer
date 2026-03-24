"""Cached text-analysis backends for token, lemma, POS, and dependency structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class AnalyzedToken:
    sentence_index: int
    token_index: int
    surface: str
    lemma: str
    pos: str | None
    char_start: int | None
    char_end: int | None
    head_token_index: int | None
    dependency_label: str | None
    morph_features: dict[str, str] = field(default_factory=dict)
    polarity: str | None = None


@dataclass(frozen=True)
class AnalyzedSentence:
    index: int
    text: str
    char_start: int | None
    char_end: int | None
    tokens: tuple[AnalyzedToken, ...]


@dataclass(frozen=True)
class TextAnalysis:
    lang: str
    text: str
    sentences: tuple[AnalyzedSentence, ...]
    tokens: tuple[AnalyzedToken, ...]


class TextAnalysisBackend(Protocol):
    def analyze(self, lang: str, text: str) -> TextAnalysis: ...


class StanzaAnalysisBackend:
    def __init__(self, use_gpu: bool = True) -> None:
        self._use_gpu = use_gpu
        self._pipelines: dict[str, object] = {}
        self._analysis_cache: dict[tuple[str, str], TextAnalysis] = {}

    def analyze(self, lang: str, text: str) -> TextAnalysis:
        cached = self._analysis_cache.get((lang, text))
        if cached is not None:
            return cached

        pipeline = self._pipeline(lang)
        document = pipeline(text)
        sentences: list[AnalyzedSentence] = []
        flat_tokens: list[AnalyzedToken] = []
        search_from = 0

        for sentence_index, sentence in enumerate(document.sentences, start=1):
            sentence_text = _resolve_sentence_text(sentence)
            sentence_start = _safe_find(text, sentence_text, search_from)
            sentence_end = sentence_start + len(sentence_text) if sentence_start is not None else None
            if sentence_end is not None:
                search_from = sentence_end

            sentence_tokens: list[AnalyzedToken] = []
            previous_word = None
            for token_index, word in enumerate(sentence.words, start=1):
                token_start = getattr(word, "start_char", None)
                token_end = getattr(word, "end_char", None)
                polarity = _resolve_token_polarity(
                    word.text,
                    word.lemma or word.text,
                    getattr(word, "upos", None),
                    getattr(word, "feats", None),
                )
                if (
                    polarity is None
                    and getattr(word, "upos", None) in {"VERB", "AUX"}
                    and previous_word is not None
                    and getattr(previous_word, "text", "").casefold() == "nie"
                ):
                    polarity = "neg"
                analyzed_token = AnalyzedToken(
                    sentence_index=sentence_index,
                    token_index=token_index,
                    surface=word.text,
                    lemma=word.lemma or word.text,
                    pos=word.upos,
                    char_start=token_start,
                    char_end=token_end,
                    head_token_index=_normalize_head(getattr(word, "head", None)),
                    dependency_label=getattr(word, "deprel", None),
                    morph_features=_parse_morph_features(getattr(word, "feats", None)),
                    polarity=polarity,
                )
                sentence_tokens.append(analyzed_token)
                flat_tokens.append(analyzed_token)
                previous_word = word

            sentences.append(
                AnalyzedSentence(
                    index=sentence_index,
                    text=sentence_text,
                    char_start=sentence_start,
                    char_end=sentence_end,
                    tokens=tuple(sentence_tokens),
                )
            )

        analysis = TextAnalysis(
            lang=lang,
            text=text,
            sentences=tuple(sentences),
            tokens=tuple(flat_tokens),
        )
        self._analysis_cache[(lang, text)] = analysis
        return analysis

    def _pipeline(self, lang: str) -> object:
        cached = self._pipelines.get(lang)
        if cached is not None:
            return cached
        import stanza

        pipeline = stanza.Pipeline(
            lang=lang,
            processors="tokenize,pos,lemma,depparse",
            use_gpu=self._use_gpu,
            device="cuda" if self._use_gpu else "cpu",
            tokenize_pretokenized=False,
            verbose=False,
        )
        self._pipelines[lang] = pipeline
        return pipeline


def _resolve_sentence_text(sentence: object) -> str:
    text = getattr(sentence, "text", None)
    if isinstance(text, str) and text:
        return text
    return " ".join(word.text for word in sentence.words)


def _safe_find(text: str, fragment: str, start: int) -> int | None:
    if not fragment:
        return None
    position = text.find(fragment, start)
    if position >= 0:
        return position
    return None


def _normalize_head(value: object) -> int | None:
    if value in (None, 0):
        return None
    return int(value)


def _parse_morph_features(value: object) -> dict[str, str]:
    if not isinstance(value, str) or not value:
        return {}
    result: dict[str, str] = {}
    for part in value.split("|"):
        if "=" not in part:
            continue
        key, raw_value = part.split("=", 1)
        result[key] = raw_value
    return result


def _resolve_token_polarity(
    surface: str,
    lemma: str,
    pos: str | None,
    feats: object,
) -> str | None:
    morph_features = _parse_morph_features(feats)
    polarity = morph_features.get("Polarity")
    if polarity == "Neg":
        return "neg"
    if polarity == "Pos":
        return "pos"

    normalized_surface = surface.casefold()
    normalized_lemma = lemma.casefold()
    if pos == "PART" and normalized_surface == "nie":
        return "neg"
    if normalized_surface.startswith("ne") and pos in {"VERB", "AUX", "ADJ", "ADV"}:
        return "neg"
    if normalized_lemma.startswith("ne") and pos in {"VERB", "AUX", "ADJ", "ADV"}:
        return "neg"
    return None
