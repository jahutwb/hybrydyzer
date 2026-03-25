"""Runtime collector for alignment profiling sidecars."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from threading import Lock

from hybrydyzer.models.alignment_profiling import AlignmentChapterProfiling, AlignmentRunProfiling


class AlignmentProfiler:
    """Mutable collector used during one alignment run."""

    def __init__(self, *, source_snapshot_id: str, target_snapshot_id: str) -> None:
        self._run = AlignmentRunProfiling(
            source_snapshot_id=source_snapshot_id,
            target_snapshot_id=target_snapshot_id,
            chapter_profiles=[],
        )
        self._current: AlignmentChapterProfiling | None = None
        self._lock = Lock()

    def start_chapter(
        self,
        *,
        chapter_index: int,
        source_paragraph_count: int,
        target_paragraph_count: int,
        source_sentence_count: int,
        target_sentence_count: int,
    ) -> None:
        self._current = AlignmentChapterProfiling(
            chapter_index=chapter_index,
            source_paragraph_count=source_paragraph_count,
            target_paragraph_count=target_paragraph_count,
            source_sentence_count=source_sentence_count,
            target_sentence_count=target_sentence_count,
        )

    def finish_chapter(self) -> None:
        if self._current is None:
            return
        with self._lock:
            if self._current is None:
                return
            self._run.chapter_profiles.append(self._current)
            self._current = None

    @contextmanager
    def stage(self, stage_name: str):
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            with self._lock:
                if self._current is not None:
                    current_value = getattr(self._current, stage_name)
                    setattr(self._current, stage_name, current_value + elapsed)

    def increment(self, field_name: str, amount: int = 1) -> None:
        with self._lock:
            if self._current is None:
                return
            current_value = getattr(self._current, field_name)
            setattr(self._current, field_name, current_value + amount)

    def model(self) -> AlignmentRunProfiling:
        return self._run
