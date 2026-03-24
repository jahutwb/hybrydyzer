# Implementation Backlog

## Priorytet 1

- zamodelować etap ingest/preprocess dla EPUB:
  - source document manifest
  - parsed corpus snapshot
  - provenance metadata
- zamodelować kontrakty Pydantic dla:
  - `alignment_artifact`
  - `hybridization_plan`
  - `notes_glossary_plan`
  - `report`
- dopiąć eksport JSON Schema z modeli albo walidację zgodności z plikami w `schemas/`

## Priorytet 2

- dodać parser EPUB i normalizer korpusu
- dodać modele `language_pair_profile`
- dodać modele `reader_profile`
- dodać modele `book_profile`
- dodać loader `experiment_config`

## Priorytet 3

- zbudować generator raportu
- zbudować planner przypisów i słowniczka
- zbudować renderer wykonawczy

## Priorytet 4

- przygotować pierwszy profil wdrożeniowy:
  - `pl-cs`
  - `szwejk`
- jawnie opisać wspólny zakres, bo CZ kończy się w połowie polskiego rozdziału 29
