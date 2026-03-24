"""Sentence-level alignment inside an already matched paragraph pair."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.paragraph_aligner import ParagraphAlignerConfig, score_paragraph_pair_texts
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.alignment.span_aligner import SpanAlignerConfig, attach_span_alignment_to_sentence_candidate
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, CharacterSpan
from hybrydyzer.models.ingest import Paragraph, Sentence


@dataclass(frozen=True)
class SentenceAlignerConfig:
    paragraph_config: ParagraphAlignerConfig
    grouping_penalty: float = 0.06
    supported_moves: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2))
    span_config: SpanAlignerConfig | None = None


def align_paragraph_sentences(
    source_paragraph: Paragraph,
    target_paragraph: Paragraph,
    embedding_backend: EmbeddingBackend,
    config: SentenceAlignerConfig,
    *,
    source_lang: str = "source",
    target_lang: str = "target",
    profiler: AlignmentProfiler | None = None,
) -> AlignmentArtifact:
    """Build a full-coverage sentence alignment inside one paragraph pair."""

    source_sentences = source_paragraph.sentences
    target_sentences = target_paragraph.sentences
    source_count = len(source_sentences)
    target_count = len(target_sentences)
    _prepare_sentence_texts(source_sentences, target_sentences, embedding_backend, config.supported_moves)

    with profiler.stage("sentence_alignment_seconds") if profiler is not None else _nullcontext():
        dp: list[list[float]] = [[inf] * (target_count + 1) for _ in range(source_count + 1)]
        backpointers: dict[tuple[int, int], tuple[int, int]] = {}
        move_scores: dict[tuple[int, int], dict[str, float]] = {}
        dp[0][0] = 0.0

        for i in range(source_count + 1):
            for j in range(target_count + 1):
                if dp[i][j] == inf:
                    continue
                for source_step, target_step in config.supported_moves:
                    next_i = i + source_step
                    next_j = j + target_step
                    if next_i > source_count or next_j > target_count:
                        continue
                    source_group = source_sentences[i:next_i]
                    target_group = target_sentences[j:next_j]
                    score_components = _score_sentence_group(
                        source_group,
                        target_group,
                        embedding_backend,
                        config,
                    )
                    score = score_components["total_score"]
                    transition_cost = -score + config.grouping_penalty * (source_step + target_step - 2)
                    candidate_cost = dp[i][j] + transition_cost
                    if candidate_cost < dp[next_i][next_j]:
                        dp[next_i][next_j] = candidate_cost
                        backpointers[(next_i, next_j)] = (i, j)
                        move_scores[(next_i, next_j)] = score_components

    if dp[source_count][target_count] == inf:
        msg = f"Could not align sentence pair {source_paragraph.id} -> {target_paragraph.id}"
        raise ValueError(msg)

    candidates: list[AlignmentCandidate] = []
    cursor = (source_count, target_count)
    candidate_index = 0
    while cursor != (0, 0):
        prev_i, prev_j = backpointers[cursor]
        source_group = source_sentences[prev_i : cursor[0]]
        target_group = target_sentences[prev_j : cursor[1]]
        candidate_index += 1
        score_components = move_scores[cursor]
        source_text = " ".join(sentence.text for sentence in source_group)
        target_text = " ".join(sentence.text for sentence in target_group)
        lexical_scorer = config.paragraph_config.lexical_scorer
        sentence_candidate = AlignmentCandidate(
            candidate_id=f"{source_paragraph.id}__{target_paragraph.id}__s-{candidate_index:04d}",
            candidate_type="sentence",
            source_unit_ids=[sentence.id for sentence in source_group],
            target_unit_ids=[sentence.id for sentence in target_group],
            source_span=CharacterSpan(
                char_start=source_group[0].char_start,
                char_end=source_group[-1].char_end,
            ),
            target_span=CharacterSpan(
                char_start=target_group[0].char_start,
                char_end=target_group[-1].char_end,
            ),
            alignment_confidence=score_components["total_score"],
            score_components=score_components,
            source_surface_text=source_text,
            target_surface_text=target_text,
            source_lemmas=_lemmatize_text(lexical_scorer, source_text, side="source"),
            target_lemmas=_lemmatize_text(lexical_scorer, target_text, side="target"),
        )
        if config.span_config is not None:
            attach_span_alignment_to_sentence_candidate(
                sentence_candidate,
                source_group=source_group,
                target_group=target_group,
                embedding_backend=embedding_backend,
                config=config.span_config,
                source_lang=source_lang,
                target_lang=target_lang,
                profiler=profiler,
            )
        candidates.append(sentence_candidate)
        cursor = (prev_i, prev_j)

    candidates.reverse()
    if profiler is not None:
        profiler.increment("sentence_candidate_count", len(candidates))
        profiler.increment(
            "sentence_group_count",
            sum(
                1
                for candidate in candidates
                if len(candidate.source_unit_ids) > 1 or len(candidate.target_unit_ids) > 1
            ),
        )
    return AlignmentArtifact(
        artifact_id=f"{source_paragraph.id}__{target_paragraph.id}__sentence_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="sentence",
        source_parent_unit_id=source_paragraph.id,
        target_parent_unit_id=target_paragraph.id,
        candidates=candidates,
    )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


@dataclass(frozen=True)
class _SentenceGroup:
    sentences: tuple[Sentence, ...]
    text: str


def _score_sentence_group(
    source_group: list[Sentence],
    target_group: list[Sentence],
    embedding_backend: EmbeddingBackend,
    config: SentenceAlignerConfig,
) -> dict[str, float]:
    source_text = " ".join(sentence.text for sentence in source_group)
    target_text = " ".join(sentence.text for sentence in target_group)
    return score_paragraph_pair_texts(
        source_text,
        target_text,
        embedding_backend=embedding_backend,
        config=config.paragraph_config,
    )


def _prepare_sentence_texts(
    source_sentences: list[Sentence],
    target_sentences: list[Sentence],
    embedding_backend: EmbeddingBackend,
    supported_moves: tuple[tuple[int, int], ...],
) -> None:
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if not callable(prepare_texts):
        return

    texts: list[str] = []
    for sentences, max_group in (
        (source_sentences, max(move[0] for move in supported_moves)),
        (target_sentences, max(move[1] for move in supported_moves)),
    ):
        for start in range(len(sentences)):
            for step in range(1, max_group + 1):
                end = start + step
                if end <= len(sentences):
                    texts.append(" ".join(sentence.text for sentence in sentences[start:end]))
    prepare_texts(texts)


def _lemmatize_text(lexical_scorer, text: str, *, side: str) -> list[str]:
    if lexical_scorer is None:
        return []
    lang = lexical_scorer.source_lang if side == "source" else lexical_scorer.target_lang
    seen: set[str] = set()
    ordered: list[str] = []
    for token in lexical_scorer.lemmatizer.lemmatise(lang, text):
        lemma = token.lemma.strip()
        if not lemma:
            continue
        normalized = lemma.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(lemma)
    return ordered
