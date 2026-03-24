# AGENTS.md

## Cel repo

To repozytorium implementuje ogólny pipeline hybrydyzacji tekstów między podobnymi językami, ze szczególnym naciskiem na pary słowiańskie.

Pipeline logiczny:

1. `alignment_artifact.json`
2. `hybridization_plan.json`
3. `notes_glossary_plan.json`
4. `document_renderer` → artefakt dokumentu
5. `report_generator` → `report.json` + artefakt raportowy

Pierwszym deploymentem może być "Szwejk", ale tylko jako zestaw profili i fixture'ów.

## Najważniejsza zasada

Nie wolno zgadywać danych merytorycznych, jeśli mają pochodzić z wcześniejszej warstwy pipeline'u.

- alignment znajduje relacje `source↔target`,
- polityka hybrydyzacji wybiera kandydatów i steruje przebiegiem targetyzacji,
- planner przypisów i słowniczka podejmuje decyzje interpretacyjne,
- renderer tylko wykonuje plan,
- raport tylko analizuje wykonanie.

## Co wolno doprecyzować implementacyjnie

Wolno doprecyzować wyłącznie kwestie techniczne:

- strukturę modułów,
- nazwy helperów,
- organizację klas,
- caching,
- logowanie,
- techniczne fallbacki rendererowe,
- reprezentację wewnętrzną wykresów i segmentów.

Nie wolno samodzielnie wymyślać:

- brakujących anchorów przypisów,
- miejsca introdukcji lematu,
- treści przypisu,
- zakresów podmiany,
- logiki wyboru kandydatów sprzecznej ze specyfikacją.

## Zasady architektoniczne

- Python 3.12
- Pydantic v2 jako główne modele danych
- JSON Schema eksportowane z modeli albo utrzymywane równolegle
- `pytest` do testów
- `ruff` do lintu
- `mypy` do typecheckingu
- pierwszy backend renderera może być LaTeX/XeLaTeX
- raport może być pojedynczym statycznym `report.html`

## Kolejność implementacji

1. modele danych i walidacja
2. loader wejść JSON/YAML
3. loader profili i configów eksperymentu
4. notes/glossary plan models
5. report generator
6. renderer dokumentu
7. testy E2E

## Kontrakty wejść

Minimalne wejścia produkcyjne:

- `source_document.json`
- `target_document.json`
- `hybridization_plan.json`
- `notes_glossary_plan.json`
- `config/renderer_config.yaml`
- `templates/template.*`

Wejścia analityczne dla raportu:

- `alignment_artifact.json`
- `hybridization_plan.json`
- opcjonalnie `notes_glossary_plan.json`
- `config/report_config.yaml`

## Konfiguracja progów

Progi i heurystyki mają być jawne w YAML, a nie zaszyte po cichu w kodzie.

W szczególności:

- `config/hybridization_config.yaml`
- `config/notes_config.yaml`
- profile językowe i czytelnicze

## Definicja done

Zadanie jest ukończone dopiero wtedy, gdy:

1. modele danych przechodzą walidację,
2. istnieje test pokrywający nowe pole lub nowy przypadek,
3. nie ma cichego fallbacku merytorycznego,
4. renderer kończy się błędem walidacji przy niespójnym planie,
5. raport otwiera się jako pojedynczy artefakt bez potrzeby ręcznego składania wykresów.

## Komendy docelowe

Repo może finalnie expose'ować komendy w stylu:

- `make lint`
- `make typecheck`
- `make test`
- `make render-document`
- `make render-report`

Na starcie można zastąpić je prostszymi odpowiednikami w `pyproject.toml` lub `Makefile`.
