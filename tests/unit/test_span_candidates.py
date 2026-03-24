from __future__ import annotations

from hybrydyzer.alignment.span_candidates import build_sentence_bound_span_candidates
from hybrydyzer.models.ingest import Paragraph, Sentence


def test_build_sentence_bound_span_candidates_respects_full_sentence_boundaries() -> None:
    text = "Pierwsze zdanie. Drugie zdanie!"
    paragraph = Paragraph(
        id="p-1",
        index=1,
        text=text,
        char_start=0,
        char_end=len(text),
        sentences=[
            Sentence(
                id="p-1-s-0001",
                index=1,
                text="Pierwsze zdanie.",
                char_start=0,
                char_end=len("Pierwsze zdanie."),
            ),
            Sentence(
                id="p-1-s-0002",
                index=2,
                text="Drugie zdanie!",
                char_start=len("Pierwsze zdanie. "),
                char_end=len(text),
            ),
        ],
        source_fragments=[],
        kind="paragraph",
    )

    candidates = build_sentence_bound_span_candidates(paragraph, max_sentences_per_candidate=2)

    assert [candidate.text for candidate in candidates] == [
        "Pierwsze zdanie.",
        "Pierwsze zdanie. Drugie zdanie!",
        "Drugie zdanie!",
    ]
    assert all(candidate.text.endswith((".", "!", "?")) for candidate in candidates)
