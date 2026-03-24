"""Helpers for discovering raw text sources and corpus snapshots."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hybrydyzer.paths import CORPUS_DIR, RAW_TEXTS_DIR


@dataclass(frozen=True)
class RawSource:
    language: str
    path: Path
    is_primary: bool


@dataclass(frozen=True)
class CorpusSnapshotSummary:
    path: Path
    chapter_count: int


def collect_raw_sources() -> dict[str, list[RawSource]]:
    """Collect raw sources grouped by language directory."""

    grouped: dict[str, list[RawSource]] = {}
    if not RAW_TEXTS_DIR.exists():
        return grouped

    for language_dir in sorted(path for path in RAW_TEXTS_DIR.iterdir() if path.is_dir()):
        items: list[RawSource] = []
        for path in sorted(file for file in language_dir.iterdir() if file.is_file()):
            items.append(
                RawSource(
                    language=language_dir.name,
                    path=path,
                    is_primary=path.suffix.lower() == ".epub",
                )
            )
        grouped[language_dir.name] = items
    return grouped


def load_corpus_snapshot_summary() -> dict[str, CorpusSnapshotSummary]:
    """Load a minimal summary from parsed corpus snapshots."""

    summaries: dict[str, CorpusSnapshotSummary] = {}
    if not CORPUS_DIR.exists():
        return summaries

    for path in sorted(CORPUS_DIR.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        chapters = data.get("chapters", [])
        if not isinstance(chapters, list):
            msg = f"Snapshot {path} has invalid 'chapters' payload"
            raise ValueError(msg)
        summaries[path.name] = CorpusSnapshotSummary(path=path, chapter_count=len(chapters))
    return summaries
