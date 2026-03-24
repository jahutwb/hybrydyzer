# Specyfikacja systemu raportowania hybrydyzacji source→target
## Wersja implementacyjna dla systemu ogólnego

## 1. Cel systemu

System raportowy służy do:

1. oceny jakości strategii hybrydyzacji,
2. diagnozy błędów sterowania `G(x)` vs `H(x)`,
3. analizy decyzji selekcyjnych,
4. kalibracji progów, wag i krzywych ekspozycji.

Raport nie wpływa na pipeline wykonawczy. Jest warstwą analityczną.

## 2. Miejsce w pipeline

```text
alignment_artifact
→ hybridization_plan
→ notes_glossary_plan
→ report_generator
→ report.json + plots/
```

## 3. Wejścia

Wymagane:

- `alignment_artifact.json`
- `hybridization_plan.json`

Opcjonalne:

- `notes_glossary_plan.json`
- `renderer_validation_report.json`

## 4. Główna struktura raportu

```json
{
  "metadata": {},
  "global_metrics": {},
  "curve_data": {},
  "unit_stats": [],
  "candidate_stats": {},
  "distributions": {},
  "diagnostics": {}
}
```

Nazewnictwo raportowe może używać etykiet projektowych zależnych od wdrożenia, ale pola logiczne muszą pozostać ogólne.

## 5. Wykresy wymagane

### 5.1. `G(x)` vs `H(x)`

Raport musi zawierać dane:

```json
{
  "x": [],
  "G": [],
  "H": []
}
```

Punkty `x` muszą odpowiadać stabilnym punktom progresu po osi źródłowej, zwykle końcom akapitów.

### 5.2. Error curve

Raport musi zawierać:

`error(x) = |H(x) - G(x)|`

### 5.3. Target exposure per unit

Dla każdej jednostki nadrzędnej, zwykle rozdziału:

```json
{
  "unit_id": "ch_001",
  "actual_target_exposure": 0.42,
  "target_target_exposure": 0.40
}
```

### 5.4. Granularność podstawień

Kluczowy wykres ma pokazywać, jakie typy kandydatów generują targetyzację.

Liczymy wkład w `marginal_gain`, nie liczbę kandydatów.

System musi wspierać logiczne typy:

- `token`
- `span`
- `sentence`
- `paragraph`
- inne typy zarejestrowane przez system

Minimalny kształt danych:

```json
{
  "unit_id": "ch_001",
  "type_contributions": {
    "span": {
      "free": 200,
      "budget": 140
    }
  },
  "type_shares": {
    "span": {
      "free": 0.24,
      "budget": 0.17
    }
  }
}
```

### 5.5. Wzrost znajomości lematów

Raport musi zawierać serię:

```json
{
  "x": [],
  "familiar_target_lemma_count": []
}
```

## 6. Wykresy diagnostyczne

System powinien generować co najmniej:

- histogram `alignment_confidence` dla wszystkich kandydatów,
- histogram `alignment_confidence` dla kandydatów wybranych,
- histogram `marginal_gain`,
- scatter `alignment_confidence` vs `marginal_gain`,
- scatter `familiarity_ratio` vs decyzja selekcyjna.

## 7. Metryki globalne

Minimalny zestaw:

```json
{
  "mean_error": 0.0,
  "max_error": 0.0,
  "area_error": 0.0,
  "total_candidates": 0,
  "selected_candidates": 0,
  "avg_confidence_all": 0.0,
  "avg_confidence_selected": 0.0,
  "final_target_exposure": 0.0,
  "total_familiar_target_lemmas": 0
}
```

## 8. Obliczenia podstawowe

### 8.1. Marginal gain

```python
def marginal_gain(candidate, covered_source):
    return len(set(candidate.covered_source_positions) - covered_source)
```

### 8.2. Aktualizacja `H(x)`

```python
H(x) = covered_source_positions / total_source_positions
```

### 8.3. Contribution per type

```python
for candidate in selected_candidates:
    gain = marginal_gain(candidate)
    candidate_type = candidate.candidate_type
    selection_mode = candidate.selection_mode
    stats[candidate_type][selection_mode] += gain
```

## 9. Najważniejsze sygnały jakości

System raportowy powinien wspierać ocenę, czy:

- `G(x)` jest bliskie `H(x)`,
- error jest niski i stabilny,
- wzrost znajomości lematów jest płynny,
- `alignment_confidence_selected > alignment_confidence_all`,
- granularność podstawień jest zbalansowana.

## 10. Patologie, które raport ma ujawniać

Raport ma umożliwiać wykrycie:

- trwałego overshootu lub undershootu,
- burstów nowych lematów,
- dominacji mikro-spanów,
- nadmiernych zamian całych akapitów,
- nadreprezentacji kandydatów low-confidence,
- nieoczekiwanych różnic między trybem `free` i `budget`.

## 11. Zakres core vs profile

Do core należą:

- definicja raportowych miar `G`, `H`, `error`,
- liczenie wkładu przez `marginal_gain`,
- kontrakt `report.json`,
- obowiązkowe wykresy i diagnostyka.

Do `language_pair_profile` należą:

- etykiety raportowe specyficzne dla pary językowej,
- locale wykresów,
- klasyfikacje pomocnicze kandydatów zależne od języka.

Do `book_profile` należą:

- grupowanie po jednostkach książki,
- nadpisania nazw części, rozdziałów i zakresów,
- porównania do wersji bazowej konkretnego wydania.

Do konfiguracji eksperymentu należą:

- wybór wykresów opcjonalnych,
- agregacja po poziomach,
- szczegółowość diagnostyki,
- eksport backendów.

## 12. Pierwsze wdrożenie: Szwejk

Pierwsze raporty mogą nadal używać nazw projektowych typu "czeskość" w legendach i dashboardach dla wdrożenia "Szwejk PL→CZ". Nie wolno jednak używać tych etykiet jako nazw pól bazowego modelu danych.
