from __future__ import annotations

from hybrydyzer.text_analysis import StanzaAnalysisBackend


class _FakeWord:
    def __init__(
        self,
        text: str,
        lemma: str,
        upos: str,
        *,
        start_char: int,
        end_char: int,
        head: int,
        deprel: str,
        feats: str | None = None,
    ) -> None:
        self.text = text
        self.lemma = lemma
        self.upos = upos
        self.start_char = start_char
        self.end_char = end_char
        self.head = head
        self.deprel = deprel
        self.feats = feats


class _FakeSentence:
    def __init__(self, text: str, words: list[_FakeWord]) -> None:
        self.text = text
        self.words = words


class _FakeDocument:
    def __init__(self, sentences: list[_FakeSentence]) -> None:
        self.sentences = sentences


def test_stanza_analysis_backend_caches_full_analysis_by_lang_and_text() -> None:
    backend = StanzaAnalysisBackend(use_gpu=False)
    calls: list[str] = []

    def fake_pipeline(text: str) -> _FakeDocument:
        calls.append(text)
        return _FakeDocument(
            [
                _FakeSentence(
                    "Dobry wojak.",
                    [
                        _FakeWord(
                            "Dobry",
                            "dobry",
                            "ADJ",
                            start_char=0,
                            end_char=5,
                            head=2,
                            deprel="amod",
                        ),
                        _FakeWord(
                            "wojak",
                            "wojak",
                            "NOUN",
                            start_char=6,
                            end_char=11,
                            head=0,
                            deprel="root",
                        ),
                    ],
                )
            ]
        )

    backend._pipelines["pl"] = fake_pipeline

    first = backend.analyze("pl", "Dobry wojak.")
    second = backend.analyze("pl", "Dobry wojak.")

    assert calls == ["Dobry wojak."]
    assert first is second
    assert first.sentences[0].text == "Dobry wojak."
    assert first.tokens[0].lemma == "dobry"
    assert first.tokens[0].head_token_index == 2
    assert first.tokens[1].dependency_label == "root"


def test_stanza_analysis_backend_extracts_negation_polarity_from_morph_features() -> None:
    backend = StanzaAnalysisBackend(use_gpu=False)

    def fake_pipeline(_: str) -> _FakeDocument:
        return _FakeDocument(
            [
                _FakeSentence(
                    "On nezapálil chrám.",
                    [
                        _FakeWord(
                            "On",
                            "on",
                            "PRON",
                            start_char=0,
                            end_char=2,
                            head=2,
                            deprel="nsubj",
                        ),
                        _FakeWord(
                            "nezapálil",
                            "zapálit",
                            "VERB",
                            start_char=3,
                            end_char=13,
                            head=0,
                            deprel="root",
                            feats="Mood=Ind|Number=Sing|Person=3|Polarity=Neg|Tense=Past|VerbForm=Fin|Voice=Act",
                        ),
                        _FakeWord(
                            "chrám",
                            "chrám",
                            "NOUN",
                            start_char=14,
                            end_char=19,
                            head=2,
                            deprel="obj",
                        ),
                    ],
                )
            ]
        )

    backend._pipelines["cs"] = fake_pipeline

    analysis = backend.analyze("cs", "On nezapálil chrám.")

    assert analysis.tokens[1].lemma == "zapálit"
    assert analysis.tokens[1].polarity == "neg"
    assert analysis.tokens[1].morph_features["Polarity"] == "Neg"


def test_stanza_analysis_backend_can_prepare_texts_into_cache() -> None:
    backend = StanzaAnalysisBackend(use_gpu=False)
    calls: list[str] = []

    def fake_pipeline(text: str) -> _FakeDocument:
        calls.append(text)
        return _FakeDocument(
            [
                _FakeSentence(
                    text,
                    [
                        _FakeWord(
                            text,
                            text.casefold(),
                            "NOUN",
                            start_char=0,
                            end_char=len(text),
                            head=0,
                            deprel="root",
                        )
                    ],
                )
            ]
        )

    backend._pipelines["pl"] = fake_pipeline

    backend.prepare_texts("pl", ["Ala", "Kot", "Ala"])
    backend.analyze("pl", "Ala")

    assert calls == ["Ala", "Kot"]
