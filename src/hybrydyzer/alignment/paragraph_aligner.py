"""Monotonic paragraph alignment for a pair of already-matched chapters."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
import re

from hybrydyzer.alignment.embeddings import EmbeddingBackend
from hybrydyzer.alignment.lexical import LexicalCoverageScorer
from hybrydyzer.alignment.profiling import AlignmentProfiler
from hybrydyzer.models.alignment import AlignmentArtifact, AlignmentCandidate, CharacterSpan
from hybrydyzer.models.ingest import Chapter, Paragraph


@dataclass(frozen=True)
class ParagraphAlignerConfig:
    grouping_penalty: float = 0.08
    length_weight: float = 0.10
    embedding_weight: float = 0.70
    lexical_weight: float = 0.10
    form_similarity_weight: float = 0.05
    number_weight: float = 0.05
    anchor_weight: float = 0.03
    supported_moves: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2))
    lexical_scorer: LexicalCoverageScorer | None = None


def align_chapter_paragraphs(
    source_chapter: Chapter,
    target_chapter: Chapter,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
    source_lang: str = "source",
    target_lang: str = "target",
    profiler: AlignmentProfiler | None = None,
) -> AlignmentArtifact:
    """Align paragraphs inside a pair of already-matched chapters."""

    source_paragraphs = source_chapter.paragraphs
    target_paragraphs = target_chapter.paragraphs
    source_count = len(source_paragraphs)
    target_count = len(target_paragraphs)
    _prepare_group_texts(source_paragraphs, target_paragraphs, embedding_backend, config.supported_moves)

    with profiler.stage("paragraph_alignment_seconds") if profiler is not None else _nullcontext():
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
                    source_group = source_paragraphs[i:next_i]
                    target_group = target_paragraphs[j:next_j]
                    score_components = _score_group(source_group, target_group, embedding_backend, config)
                    score = score_components["total_score"]
                    transition_cost = -score + config.grouping_penalty * (source_step + target_step - 2)
                    candidate_cost = dp[i][j] + transition_cost
                    if candidate_cost < dp[next_i][next_j]:
                        dp[next_i][next_j] = candidate_cost
                        backpointers[(next_i, next_j)] = (i, j)
                        move_scores[(next_i, next_j)] = score_components

    if dp[source_count][target_count] == inf:
        msg = f"Could not align chapter pair {source_chapter.id} -> {target_chapter.id}"
        raise ValueError(msg)

    candidates: list[AlignmentCandidate] = []
    cursor = (source_count, target_count)
    candidate_index = 0
    while cursor != (0, 0):
        prev_i, prev_j = backpointers[cursor]
        source_group = source_paragraphs[prev_i : cursor[0]]
        target_group = target_paragraphs[prev_j : cursor[1]]
        candidate_index += 1
        score_components = move_scores[cursor]
        source_text = "\n\n".join(paragraph.text for paragraph in source_group)
        target_text = "\n\n".join(paragraph.text for paragraph in target_group)
        candidates.append(
            AlignmentCandidate(
                candidate_id=f"{source_chapter.id}__{target_chapter.id}__c-{candidate_index:04d}",
                candidate_type="paragraph",
                source_unit_ids=[paragraph.id for paragraph in source_group],
                target_unit_ids=[paragraph.id for paragraph in target_group],
                source_span=_character_span(source_group),
                target_span=_character_span(target_group),
                alignment_confidence=score_components["total_score"],
                score_components=score_components,
                source_surface_text=source_text,
                target_surface_text=target_text,
                source_lemmas=_lemmatize_text(config.lexical_scorer, source_text, side="source"),
                target_lemmas=_lemmatize_text(config.lexical_scorer, target_text, side="target"),
            )
        )
        cursor = (prev_i, prev_j)

    candidates.reverse()
    if profiler is not None:
        profiler.increment("paragraph_candidate_count", len(candidates))
    return AlignmentArtifact(
        artifact_id=f"{source_chapter.id}__{target_chapter.id}__paragraph_alignment",
        source_lang=source_lang,
        target_lang=target_lang,
        alignment_level="paragraph",
        source_parent_unit_id=source_chapter.id,
        target_parent_unit_id=target_chapter.id,
        candidates=candidates,
    )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _score_group(
    source_group: list[Paragraph],
    target_group: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
) -> dict[str, float]:
    source_text = "\n\n".join(paragraph.text for paragraph in source_group)
    target_text = "\n\n".join(paragraph.text for paragraph in target_group)
    return score_paragraph_pair_texts(
        source_text=source_text,
        target_text=target_text,
        embedding_backend=embedding_backend,
        config=config,
    )


def score_paragraph_pair_texts(
    source_text: str,
    target_text: str,
    *,
    embedding_backend: EmbeddingBackend,
    config: ParagraphAlignerConfig,
) -> dict[str, float]:
    embedding_similarity = embedding_backend.similarity(source_text, target_text)

    source_length = len(source_text)
    target_length = len(target_text)
    length_ratio_chars = min(source_length, target_length) / max(source_length, target_length)
    lexical_result = _score_lexical_coverage(source_text, target_text, config.lexical_scorer)
    lexical_coverage_bidirectional = lexical_result["lexical_coverage_bidirectional"]
    form_similarity_bidirectional = lexical_result["form_similarity_bidirectional"]
    number_overlap = _number_overlap(source_text, target_text)
    anchor_overlap = _anchor_overlap(source_text, target_text)
    total_score = (
        config.embedding_weight * embedding_similarity
        + config.length_weight * length_ratio_chars
        + config.lexical_weight * lexical_coverage_bidirectional
        + config.form_similarity_weight * form_similarity_bidirectional
        + config.number_weight * number_overlap
        + config.anchor_weight * anchor_overlap
    )
    return {
        "embedding_similarity": embedding_similarity,
        "length_ratio_chars": length_ratio_chars,
        "lexical_coverage_bidirectional": lexical_coverage_bidirectional,
        "lexical_coverage_source2target": lexical_result["lexical_coverage_source2target"],
        "lexical_coverage_target2source": lexical_result["lexical_coverage_target2source"],
        "form_similarity_bidirectional": form_similarity_bidirectional,
        "form_similarity_source2target": lexical_result["form_similarity_source2target"],
        "form_similarity_target2source": lexical_result["form_similarity_target2source"],
        "number_overlap": number_overlap,
        "anchor_overlap": anchor_overlap,
        "total_score": total_score,
    }


def _character_span(paragraphs: list[Paragraph]) -> CharacterSpan:
    return CharacterSpan(
        char_start=paragraphs[0].char_start,
        char_end=paragraphs[-1].char_end,
    )


def _prepare_group_texts(
    source_paragraphs: list[Paragraph],
    target_paragraphs: list[Paragraph],
    embedding_backend: EmbeddingBackend,
    supported_moves: tuple[tuple[int, int], ...],
) -> None:
    prepare_texts = getattr(embedding_backend, "prepare_texts", None)
    if not callable(prepare_texts):
        return

    texts: list[str] = []
    for paragraphs, max_group in (
        (source_paragraphs, max(move[0] for move in supported_moves)),
        (target_paragraphs, max(move[1] for move in supported_moves)),
    ):
        for start in range(len(paragraphs)):
            for step in range(1, max_group + 1):
                end = start + step
                if end <= len(paragraphs):
                    texts.append("\n\n".join(paragraph.text for paragraph in paragraphs[start:end]))
    prepare_texts(texts)


def _tokenize_for_overlap(text: str) -> set[str]:
    return {token for token in re.findall(r"\w+", text.lower()) if len(token) >= 2}


def _lexical_coverage_bidirectional(source_text: str, target_text: str) -> float:
    source_tokens = _tokenize_for_overlap(source_text)
    target_tokens = _tokenize_for_overlap(target_text)
    if not source_tokens or not target_tokens:
        return 0.0
    overlap = len(source_tokens & target_tokens)
    source_coverage = overlap / len(source_tokens)
    target_coverage = overlap / len(target_tokens)
    return (source_coverage + target_coverage) / 2


def _score_lexical_coverage(
    source_text: str,
    target_text: str,
    lexical_scorer: LexicalCoverageScorer | None,
) -> dict[str, float]:
    if lexical_scorer is not None:
        result = lexical_scorer.score(source_text, target_text)
        return {
            "lexical_coverage_source2target": result.source_to_target_coverage,
            "lexical_coverage_target2source": result.target_to_source_coverage,
            "lexical_coverage_bidirectional": result.bidirectional_coverage,
            "form_similarity_source2target": result.form_similarity_source2target,
            "form_similarity_target2source": result.form_similarity_target2source,
            "form_similarity_bidirectional": result.form_similarity_bidirectional,
        }

    coverage = _lexical_coverage_bidirectional(source_text, target_text)
    return {
        "lexical_coverage_source2target": coverage,
        "lexical_coverage_target2source": coverage,
        "lexical_coverage_bidirectional": coverage,
        "form_similarity_source2target": 0.0,
        "form_similarity_target2source": 0.0,
        "form_similarity_bidirectional": 0.0,
    }


def _number_overlap(source_text: str, target_text: str) -> float:
    source_numbers = set(re.findall(r"\d+", source_text))
    target_numbers = set(re.findall(r"\d+", target_text))
    if not source_numbers and not target_numbers:
        return 0.0
    union = source_numbers | target_numbers
    if not union:
        return 0.0
    return len(source_numbers & target_numbers) / len(union)


def _anchor_overlap(source_text: str, target_text: str) -> float:
    source_anchors = {token for token in re.findall(r"\b[\w-]*[A-ZĄĆĘŁŃÓŚŹŻ][\w-]*\b", source_text)}
    target_anchors = {token for token in re.findall(r"\b[\w-]*[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][\w-]*\b", target_text)}
    if not source_anchors and not target_anchors:
        return 0.0
    union = source_anchors | target_anchors
    if not union:
        return 0.0
    return len(source_anchors & target_anchors) / len(union)


def _lemmatize_text(
    lexical_scorer: LexicalCoverageScorer | None,
    text: str,
    *,
    side: str,
) -> list[str]:
    if lexical_scorer is None:
        return []
    lang = lexical_scorer.source_lang if side == "source" else lexical_scorer.target_lang
    return _unique_lemmas(
        token.lemma for token in lexical_scorer.lemmatizer.lemmatise(lang, text)
    )


def _unique_lemmas(lemmas) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw_lemma in lemmas:
        lemma = str(raw_lemma).strip()
        if not lemma:
            continue
        normalized = lemma.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(lemma)
    return ordered
