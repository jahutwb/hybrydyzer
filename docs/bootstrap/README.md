# Codex bootstrap artifacts

Ten katalog zawiera artefakty startowe do pustego repo implementacyjnego ogólnego systemu hybrydyzacji tekstów `source→target`.

## Zawartość

- `AGENTS.md`
- `PLANS.md`
- `config/`
- `schemas/`
- `examples/`
- `templates/`
- `tests/fixtures/`

## Zasady

- `hybridization_config.yaml` steruje funkcją chwilowej ekspozycji `g(x)`.
- `G(x)` jest z niej wyprowadzana jako funkcja skumulowana, chyba że eksperyment jawnie dopuszcza override.
- `notes_config.yaml` zawiera progi i polityki przypisów.
- `renderer_config.yaml` zawiera wyłącznie konfigurację techniczną i typograficzną.
- `report_config.yaml` opisuje artefakty raportowe niezależnie od konkretnej pary językowej.

## Status wdrożeniowy

Pierwszym deploymentem systemu może pozostać "Szwejk", ale tylko jako:

- `language_pair_profile`,
- `book_profile`,
- zestaw fixture'ów i przykładów projektowych.

Żaden z tych elementów nie powinien zmieniać kontraktów core w tym katalogu.
