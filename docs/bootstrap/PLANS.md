# PLANS.md

## Etap 1 — modele danych
Cel: zamrozić kontrakty między warstwami core i profilami.

Do zrobienia:

- modele Pydantic dla `alignment_artifact.json`
- modele Pydantic dla `hybridization_plan.json`
- modele Pydantic dla `notes_glossary_plan.json`
- modele Pydantic dla `report.json`
- raport walidacyjny renderera
- eksport lub synchronizacja z JSON Schema

Wyjście etapu:

- stabilne modele
- działające testy walidacyjne

## Etap 2 — profile i konfiguracja
Cel: rozdzielić core od profili językowych, czytelniczych i książkowych.

Do zrobienia:

- `language_pair_profile`
- `reader_profile`
- `book_profile`
- `experiment_config`
- loader konfiguracji z walidacją

Wyjście etapu:

- brak krytycznych progów i heurystyk zaszytych w kodzie

## Etap 3 — report pipeline
Cel: dać artefakt analityczny do debugowania sterowania i jakości decyzji.

Do zrobienia:

- generator `report.json`
- builder wykresów `g(x)`, `G(x)`, `H(x)`, `error(x)`
- wykres granularności
- histogramy confidence i similarity
- statyczny `report.html`

Wyjście etapu:

- jednootwieralny raport HTML

## Etap 4 — notes/glossary pipeline
Cel: w pełni jawny plan interpretacyjny.

Do zrobienia:

- decyzja o potrzebie przypisu
- konstrukcja `notes_glossary_plan`
- budowa glossary entries z `lemma_index`
- testy intro anchorów i boldowania

Wyjście etapu:

- `notes_glossary_plan.json`

## Etap 5 — renderer dokumentu
Cel: deterministyczne wykonanie planu.

Do zrobienia:

- loader dokumentów `source` i `target`
- walidator spójności planów
- `segment_builder`
- `annotation_applier`
- serializacja do pierwszego backendu, np. LaTeX
- dwa przebiegi przy backendach wymagających page-aware footnotes / glossary

Wyjście etapu:

- `rendered_document`

## Etap 6 — testy E2E
Cel: zabezpieczyć całość na małym zestawie referencyjnym.

Fixture ma obejmować kilka jednostek z różnych miejsc tekstu.

Scenariusze obowiązkowe:

- kandydat `free`
- kandydat budżetowy
- jedna introdukcja z przypisem
- jedna introdukcja bez przypisu
- wpis słowniczka z `first_note_id`
- wykres `G/H` i `error`
- walidacja overlapu jako błąd krytyczny

## Zasada prowadzenia prac

Najpierw kontrakty i fixtures, potem kod wykonawczy.
