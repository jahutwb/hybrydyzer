# AGENTS.md

## Cel tej sesji

To repo jest przygotowane do implementacji ogólnego systemu hybrydyzacji tekstów `source→target`.

Pierwszy deployment:

- `language_pair_profile = pl-cs`
- `book_profile = szwejk`

ale core ma pozostać niezależny od konkretnej książki, konkretnej pary językowej i kierunku transferu.

## Źródła prawdy

Czytaj w tej kolejności:

1. `docs/specs/`
2. `docs/data_sources/`
3. `schemas/`
4. `config/`
5. `examples/`

Jeżeli pojawia się konflikt:

- specyfikacje wygrywają nad bootstrapowymi przykładami,
- schematy i przykłady należy aktualizować tak, by odzwierciedlały specyfikacje,
- nie wolno przywracać nazewnictwa ani modelu danych specyficznego dla PL→CZ do core.

## Twarde zasady implementacyjne

- używaj pojęć `source_lang`, `target_lang`, `source_span`, `target_span`, `FamiliarTargetLemmas`, `instant_target_exposure`, `cumulative_target_exposure`
- traktuj `raw_texts/` jako źródło wejściowe, a `corpus/` jako snapshot po etapie ingest/preprocess
- `g(x)` jest funkcją pierwotną, `G(x)` jest z niej wyprowadzana
- oś odniesienia pozostaje po stronie tekstu źródłowego
- targetyzacja jest liczona jako pokrycie osi źródłowej przez podstawienia targetowe
- `marginal_gain` steruje zmianą `H(x)`
- `free` i `budget` to dwa oddzielne tryby selekcji
- renderer wykonuje plan, nie zgaduje
- raport analizuje wykonanie, nie wpływa na pipeline

## Zasady pracy agenta w tym repo

- domyślnie uruchamiaj komendy poza sandboxem, jeśli jest to potrzebne do normalnej pracy lokalnej i nie jest to operacja ryzykowna
- nie zatrzymuj pracy tylko po to, by pytać o zwykłe lokalne odczyty, testy, smoke-checki i uruchomienia pipeline'u
- częściej rób małe, logiczne commity zamiast odkładać duży stan roboczy na koniec
- na bieżąco zapisuj postępy, decyzje i stan implementacji w dokumentacji repo, tak by kolejny agent mógł wejść bez odtwarzania całej historii
- po większym etapie prac aktualizuj handoff/status w `docs/`

## Czego nie robić

- nie zakładaj PL/CZ w core
- nie używaj nazw typu `czechness`, `lemma_cz`, `pl_source_span` w kontraktach core
- nie mieszaj profili językowych z logiką silnika
- nie rekonstruuj brakujących decyzji z downstreamowych artefaktów

## Oczekiwana kolejność prac

1. modele danych Pydantic i walidacja
2. ingest EPUB i snapshot corpus
3. loadery configów i profili
4. alignment artifact contract
5. hybridization plan contract
6. notes/glossary plan contract
7. report generator
8. renderer
9. testy E2E

Pierwszy task wykonawczy:

- domknąć `source_manifest` i `parsed_corpus_snapshot`
- dodać parser EPUB
- potwierdzić na fixture lub małym realnym wejściu, że pipeline ingest działa

## Minimalna definicja done

Zmiana jest gotowa dopiero wtedy, gdy:

1. model danych lub logika są objęte testem
2. nie ma cichego fallbacku merytorycznego
3. kontrakty pozostają spójne ze specyfikacjami
4. implementacja nie wprowadza regresji do modelu ogólnego
