# hybrydyzer

> **Status: archiwalne repozytorium.** To wczesniejsza, eksperymentalna wersja silnika. Nowszy kod jest rozwijany pod nazwa `hybrydyzer-next` i nie znajduje sie obecnie na tym koncie GitHub. Dzialajacy czytnik oparty na tej idei: [Przeslowo](https://przeslowo.pl). Ponizszy opis dotyczy historycznego etapu prac.

## Portfolio overview

A Python 3.12+ NLP pipeline for source-to-target literary text hybridization, with a focus on Polish-Czech alignment. The system covers ingest, corpus normalization, hierarchical alignment, hybridization policy, notes/glossary generation, rendering, reporting, and automated verification.

The repository is structured for reviewable AI-assisted development: explicit specs, schemas, tests, handoff documents, profiling artifacts, and local instructions for coding agents. The emphasis is on reproducibility, transparent decisions, and verifiable outputs rather than opaque one-shot generation.

**Core stack:** Python, Pydantic, PyYAML, pytest, mypy (strict), Ruff, optional sentence-transformers.

---

Repozytorium startowe do implementacji ogólnego systemu hybrydyzacji tekstów `source→target`, ze szczególnym naciskiem na pary języków słowiańskich.

## Cel

System ma implementować pełny pipeline od surowych EPUB-ów do artefaktów końcowych:

1. `ingest / epub parsing`
2. `preprocess / normalized corpus`
3. `alignment`
4. `hybridization policy`
5. `notes & glossary`
6. `renderer`
7. `reporting`

Pierwszym deploymentem ma być "Szwejk", ale jako zestaw profili wdrożeniowych, a nie jako założenie core.

## Struktura repo

- `docs/specs/` — specyfikacje implementacyjne
- `docs/bootstrap/` — bootstrapowe kontrakty, przykłady i template'y
- `docs/data_sources/` — opis źródeł danych i znanych ograniczeń korpusu
- `config/` — domyślne konfiguracje eksperymentu
- `schemas/` — JSON Schema kontraktów
- `examples/` — minimalne artefakty referencyjne
- `templates/` — template'y rendererów i raportów
- `raw_texts/` — surowe źródła wejściowe, docelowo EPUB-y
- `corpus/` — snapshoty po parsowaniu i segmentacji
- `src/hybrydyzer/` — kod implementacyjny
- `tests/` — testy jednostkowe, integracyjne i E2E

## Start dla implementującego Codexa

1. przeczytać `AGENTS.md`
2. przeczytać `docs/specs/`
3. przeczytać `docs/data_sources/`
4. zamrozić modele danych z `schemas/`
5. dopiero potem pisać logikę wykonawczą

Pierwszy konkretny task jest opisany w [docs/first_implementation_task.md](/home/jahu/PycharmProjects/hybrydyzer/docs/first_implementation_task.md).

## Stan repo

Repo nie jest już czystym bootstrapem.

Zaawansowanie implementacji:

- działa ingest EPUB i preprocess do snapshotu korpusu
- działa profil książki `szwejk` z przycięciem do wspólnego zakresu source/target
- działa `language_pair_profile = pl-cs`
- działa słownik lemma↔lemma oraz backend analizy tekstu przez `Stanza`
- działa hierarchiczny alignment:
  - `paragraph`
  - `sentence`
  - `span`
  - `token`

Najlepszy punkt wejścia dla kolejnego agenta to aktualny handoff:

- [docs/current_status.md](/home/jahu/PycharmProjects/hybrydyzer/docs/current_status.md)

Ten dokument opisuje:

- co już działa
- jakie decyzje merytoryczne zostały podjęte
- gdzie w kodzie szukać implementacji
- co jeszcze blokuje pełny alignment całego tekstu

## Profilowanie alignmentu

Duży alignment całej książki powinien być uruchamiany z osobnym sidecarem profilującym, a nie przez zgadywanie ETA z jednego rozdziału.

CLI `scripts/run_paragraph_alignment_pipeline.py` obsługuje teraz:

- `--profiling-json`

To zapisuje osobny artefakt pomocniczy z:

- czasem etapów `paragraph / sentence / span / token`
- liczbą kandydatów i par scorowanych
- prostym podsumowaniem typu `seconds_per_source_paragraph` i `seconds_per_source_sentence`

Sam alignment artifact pozostaje bez zmian kontraktowych i nadal trzyma w każdym kandydacie osobne `score_components`, niezależnie od `alignment_confidence`.
