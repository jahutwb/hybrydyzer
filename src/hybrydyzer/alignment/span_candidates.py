"""Sentence-bound candidate helpers for lower-level alignment."""

from __future__ import annotations

from dataclasses import dataclass

from hybrydyzer.models.ingest import Paragraph


@dataclass(frozen=True)
class SentenceBoundSpanCandidate:
    sentence_ids: list[str]
    text: str
    char_start: int
    char_end: int


def build_sentence_bound_span_candidates(
    paragraph: Paragraph,
    *,
    max_sentences_per_candidate: int = 2,
) -> list[SentenceBoundSpanCandidate]:
    """Build span candidates aligned strictly to full sentence boundaries."""

    if max_sentences_per_candidate < 1:
        raise ValueError("max_sentences_per_candidate must be >= 1")

    candidates: list[SentenceBoundSpanCandidate] = []
    sentences = paragraph.sentences
    for start_index in range(len(sentences)):
        for width in range(1, max_sentences_per_candidate + 1):
            end_index = start_index + width
            if end_index > len(sentences):
                break
            source_sentences = sentences[start_index:end_index]
            char_start = source_sentences[0].char_start
            char_end = source_sentences[-1].char_end
            candidates.append(
                SentenceBoundSpanCandidate(
                    sentence_ids=[sentence.id for sentence in source_sentences],
                    text=paragraph.text[char_start:char_end],
                    char_start=char_start,
                    char_end=char_end,
                )
            )
    return candidates
