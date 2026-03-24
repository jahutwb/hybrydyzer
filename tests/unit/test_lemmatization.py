from __future__ import annotations

from hybrydyzer.lemmatization import StanzaLemmatizerBackend
from hybrydyzer.text_analysis import AnalyzedSentence, AnalyzedToken, TextAnalysis


class _FakeWord:
    def __init__(self, text: str, lemma: str, upos: str) -> None:
        self.text = text
        self.lemma = lemma
        self.upos = upos


class _FakeSentence:
    def __init__(self, words: list[_FakeWord]) -> None:
        self.words = words


class _FakeDocument:
    def __init__(self, sentences: list[_FakeSentence]) -> None:
        self.sentences = sentences


class _FakeAnalysisBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def analyze(self, lang: str, text: str) -> TextAnalysis:
        self.calls.append((lang, text))
        token = AnalyzedToken(
            sentence_index=1,
            token_index=1,
            surface="wojak",
            lemma="wojak",
            pos="NOUN",
            char_start=0,
            char_end=5,
            head_token_index=None,
            dependency_label="root",
        )
        return TextAnalysis(
            lang=lang,
            text=text,
            sentences=(
                AnalyzedSentence(
                    index=1,
                    text=text,
                    char_start=0,
                    char_end=len(text),
                    tokens=(token,),
                ),
            ),
            tokens=(token,),
        )


def test_stanza_lemmatizer_backend_reads_tokens_from_analysis_backend() -> None:
    analysis_backend = _FakeAnalysisBackend()
    backend = StanzaLemmatizerBackend(analysis_backend=analysis_backend)

    first = backend.lemmatise("pl", "wojak")
    second = backend.lemmatise("pl", "wojak")

    assert [token.lemma for token in first] == ["wojak"]
    assert [token.lemma for token in second] == ["wojak"]
    assert analysis_backend.calls == [("pl", "wojak"), ("pl", "wojak")]
