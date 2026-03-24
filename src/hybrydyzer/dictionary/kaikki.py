"""Importer for Kaikki/Wiktextract bilingual lemma dictionaries."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from hybrydyzer.models.dictionary import BilingualLemmaDictionary, LemmaTranslationEntry


def import_kaikki_bilingual_dictionary(
    path: Path,
    source_lang: str,
    target_lang: str,
) -> BilingualLemmaDictionary:
    """Import a bilingual lemma dictionary from Kaikki-style JSONL records."""

    entries: dict[str, set[str]] = {}
    pos_by_lemma: dict[str, str] = {}

    with _open_text(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            if payload.get("lang_code") != source_lang:
                continue
            source_lemma = str(payload["word"]).strip()
            if not source_lemma:
                continue

            translations = payload.get("translations", [])
            for translation in translations:
                if translation.get("lang_code") != target_lang:
                    continue
                target_lemma = str(translation["word"]).strip()
                if not target_lemma:
                    continue
                entries.setdefault(source_lemma, set()).add(target_lemma)
                if isinstance(payload.get("pos"), str):
                    pos_by_lemma[source_lemma] = payload["pos"]

    return BilingualLemmaDictionary(
        dictionary_id=f"kaikki_{source_lang}_{target_lang}",
        source_lang=source_lang,
        target_lang=target_lang,
        entries={
            source_lemma: LemmaTranslationEntry(
                source_lemma=source_lemma,
                target_lemmas=sorted(target_lemmas),
                pos=pos_by_lemma.get(source_lemma),
            )
            for source_lemma, target_lemmas in sorted(entries.items())
        },
    )


def merge_bilingual_dictionaries(
    forward_dictionary: BilingualLemmaDictionary,
    reverse_dictionary: BilingualLemmaDictionary,
) -> BilingualLemmaDictionary:
    """Merge forward and reversed evidence into a single source->target dictionary."""

    if forward_dictionary.source_lang != reverse_dictionary.source_lang:
        msg = "Merged dictionaries must share source_lang"
        raise ValueError(msg)
    if forward_dictionary.target_lang != reverse_dictionary.target_lang:
        msg = "Merged dictionaries must share target_lang"
        raise ValueError(msg)

    merged_entries: dict[str, set[str]] = {}
    pos_by_lemma: dict[str, str | None] = {}

    for dictionary in (forward_dictionary, reverse_dictionary):
        for source_lemma, entry in dictionary.entries.items():
            merged_entries.setdefault(source_lemma, set()).update(entry.target_lemmas)
            if entry.pos is not None:
                pos_by_lemma[source_lemma] = entry.pos

    return BilingualLemmaDictionary(
        dictionary_id=f"merged_{forward_dictionary.dictionary_id}_{reverse_dictionary.dictionary_id}",
        source_lang=forward_dictionary.source_lang,
        target_lang=forward_dictionary.target_lang,
        entries={
            source_lemma: LemmaTranslationEntry(
                source_lemma=source_lemma,
                target_lemmas=sorted(target_lemmas),
                pos=pos_by_lemma.get(source_lemma),
            )
            for source_lemma, target_lemmas in sorted(merged_entries.items())
        },
    )


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")
