# Repo Layout

## Dokumentacja

- `docs/specs/` — specyfikacje rdzeniowe
- `docs/bootstrap/` — bootstrapowe artefakty referencyjne
- `docs/data_sources/` — opis surowych źródeł i snapshotów korpusu
- `docs/implementation_backlog.md` — kolejność prac

## Dane kontraktowe

- `config/` — domyślne konfiguracje
- `schemas/` — JSON Schema
- `examples/` — minimalne przykłady
- `templates/` — template'y rendererów i raportów
- `raw_texts/` — wejściowe EPUB-y i pomocnicze źródła referencyjne
- `corpus/` — snapshoty po parsowaniu i segmentacji

## Kod

- `src/hybrydyzer/ingest/`
- `src/hybrydyzer/alignment/`
- `src/hybrydyzer/hybridization/`
- `src/hybrydyzer/notes/`
- `src/hybrydyzer/rendering/`
- `src/hybrydyzer/reporting/`
- `src/hybrydyzer/profiles/`
- `src/hybrydyzer/models/`

## Testy

- `tests/unit/`
- `tests/integration/`
- `tests/e2e/`
