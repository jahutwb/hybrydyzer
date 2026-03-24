# Specyfikacja polityki hybrydyzacji source→target
## Wersja implementacyjna dla silnika ogólnego

## 1. Cel systemu

Celem polityki hybrydyzacji jest stopniowe przekształcanie `source_text` w tekst coraz bardziej nasycony elementami `target_lang`, w sposób:

- sterowany globalną funkcją chwilowej ekspozycji języka docelowego,
- wykonywany lokalnie na kolejnych parach alignowanych segmentów źródłowych,
- oparty na wcześniej wyznaczonych kandydatach alignmentowych,
- uwzględniający rosnący zbiór `FamiliarTargetLemmas`,
- odporny na różną długość `source_span` i `target_span`,
- niezależny od konkretnej pary językowej, kierunku transferu i konkretnej książki.

System nie przypisuje pojedynczym tokenom częściowej "procentowej targetowości". Steruje pokryciem osi źródłowej przez wstawienia targetowe.

Produkt polityki nie jest tekstem końcowym. Produktem jest jawny `hybridization_plan`, który stanowi kontrakt wykonawczy dla renderera, systemu przypisów i raportowania.

## 2. Model ogólny i nazewnictwo core

W warstwie core obowiązują następujące pojęcia:

- `source_lang`
- `target_lang`
- `reader_model`
- `source_text`
- `target_text`
- `source_span`
- `target_span`
- `CoveredSource`
- `FamiliarTargetLemmas`
- `instant_target_exposure`
- `cumulative_target_exposure`
- `hybridization_candidate`
- `hybridization_plan`

Nazwy projektowe typu "czeskość", "spolszczenie" lub "slowakizacja" mogą występować wyłącznie w etykietach raportowych, fixture'ach i profilach wdrożeniowych.

## 3. Oś odniesienia i definicja targetyzacji

### 3.1. Oś odniesienia

Jedyną osią odniesienia dla polityki jest tekst źródłowy.

To oznacza, że:

- progres liczony jest po stronie `source_text`,
- pokrycie liczone jest po stronie `source_text`,
- konflikty i overlapy kandydatów analizowane są po stronie `source_text`,
- różnica długości między `source_span` i `target_span` nie zmienia definicji pokrycia.

### 3.2. Pokrycie targetowe

Jeżeli kandydat zastępuje:

- 3 tokeny `source` przez 2 tokeny `target`,
- albo 2 tokeny `source` przez 4 tokeny `target`,

to na potrzeby polityki pokrycie wynosi odpowiednio:

- 3 tokeny `source`,
- 2 tokeny `source`.

Targetyzacja jest więc liczona jako pokrycie osi źródłowej, a nie długość tekstu wynikowego.

## 4. Funkcja chwilowej ekspozycji i funkcja skumulowana

### 4.1. Pierwotna jest funkcja chwilowa `g(x)`

Podstawową decyzją strategiczną polityki jest wybór funkcji:

`g(x) = instant_target_exposure`

gdzie `x ∈ [0,1]` oznacza znormalizowany progres po osi tekstu źródłowego.

`g(x)` opisuje tempo narastania targetyzacji, a nie skumulowany stan pokrycia.

Silnik musi wspierać co najmniej następujące rodziny funkcji:

- liniowe,
- potęgowe,
- sigmoidalne,
- odcinkowe,
- zadane punktami kontrolnymi,
- adaptery dostarczone przez konfigurację eksperymentu.

### 4.2. Z `g(x)` wynika `G(x)`

Skumulowana funkcja targetyzacji:

`G(x) = cumulative_target_exposure`

jest pochodną decyzji o `g(x)`, tj. wynika z całkowania lub dyskretnej akumulacji `g(x)` z normalizacją do warunków brzegowych:

- `G(0) = 0`
- `G(1) = 1`

Wymaganie semantyczne:

- najpierw definiujemy `g(x)`,
- dopiero z niej wyprowadzamy `G(x)`.

Core nie może odwracać tej zależności. Jedyny wyjątek to jawny tryb eksperymentalny, w którym konfiguracja dostarcza gotową postać `G(x)` i oznacza to explicite.

### 4.3. Punkty ewaluacji

W praktyce wykonawczej `x` jest ewaluowane na stabilnych punktach osi źródłowej, zwykle:

- na końcach alignowanych akapitów,
- na końcach innych segmentów wykonawczych zdefiniowanych przez `book_profile`.

## 5. Stan rzeczywisty systemu

Rzeczywisty stan hybrydyzacji opisuje funkcja:

`H(x)`

gdzie `H(x)` oznacza, jaka część tekstu źródłowego do miejsca `x` została już pokryta podstawieniami targetowymi.

Minimalny stan wykonawczy:

- `CoveredSource`
- `InsertedCandidates`
- `FamiliarTargetLemmas`
- `CurrentProgressSource`
- `source_lang`
- `target_lang`
- `reader_model`

### 5.1. Błąd sterowania

Odległość od stanu oczekiwanego definiujemy jako:

`error(x) = |H(x) - G(x)|`

Polityka może dopuścić zarówno undershoot, jak i overshoot. Kryterium poprawy kroku jest wyłącznie zmniejszenie `error(x)`.

## 6. Kandydaci hybrydyzacji

Każdy `hybridization_candidate` musi zawierać co najmniej:

- `candidate_id`
- `candidate_type`
- `source_span`
- `target_span`
- `covered_source_positions`
- `target_surface_text`
- `target_lemmas`
- `new_target_lemmas`
- `alignment_confidence`
- `policy_features`

### 6.1. Nominal coverage i marginal gain

Należy rozróżniać:

- `nominal_coverage`: pełny zakres osi źródłowej obejmowany przez kandydata,
- `marginal_gain`: realny przyrost pokrycia względem bieżącego `CoveredSource`.

Formalnie:

`marginal_gain(c) = |CoveredSource ∪ cover_source(c)| - |CoveredSource|`

To `marginal_gain`, a nie `nominal_coverage`, steruje zmianą `H(x)`.

Kandydaci z `marginal_gain = 0` nie są wybierani.

## 7. Oswojone lematy docelowe

### 7.1. Rola

`FamiliarTargetLemmas` wspiera:

- konsekwencję leksykalną,
- obniżanie kosztu poznawczego kolejnych wystąpień,
- wydzielony tryb selekcji kandydatów gratisowych.

### 7.2. Polityka oswajania

Domyślna polityka core:

- wszystkie lematy `target` przyjętego kandydata trafiają do `FamiliarTargetLemmas`,
- familiarity ratio liczymy na osobno konfigurowalnym podzbiorze POS-ów treściowych.

Core wymaga tylko interfejsu:

- lista lematów docelowych kandydata,
- lista lematów nowych,
- funkcja klasyfikacji POS wykorzystywanych do familiarity ratio.

To, jakie POS-y są traktowane jako treściowe, należy do `language_pair_profile`.

## 8. Kandydaci gratisowi

### 8.1. Definicja

Kandydat wchodzi do puli gratisowej, gdy jednocześnie:

- `alignment_confidence >= min_alignment_confidence`
- `familiarity_ratio >= threshold_free`
- `marginal_gain > 0`

### 8.2. Semantyka "gratis"

"Gratis" oznacza wyłącznie osobny tryb selekcji. Kandydat gratisowy:

- nie konkuruje z kandydatami budżetowymi,
- jest wybierany na podstawie familiarity,
- po przyjęciu normalnie wpływa na `CoveredSource`, `H(x)` i `FamiliarTargetLemmas`.

### 8.3. Overshoot po gratisach

Gratisy mogą spowodować overshoot względem `G(x)`. Jest to dopuszczalne.

Jeżeli po przyjęciu gratisów `H(x) > G(x)`, w bieżącym kroku nie dobiera się kandydatów budżetowych. System czeka na dalszy progres osi źródłowej.

### 8.4. Składanie puli gratisowej

Polityka gratisowa:

1. wyznacza wszystkie kandydaty spełniające warunki gratisowości,
2. analizuje ich overlapy po osi źródłowej,
3. preferuje większe kandydaty przy pełnym zawieraniu,
4. buduje jawną, deterministyczną unię przyjętych gratisów.

Przypadki częściowych, niesymetrycznych overlapów mają być jawnie raportowane w planie lub w raporcie diagnostycznym.

## 9. Kandydaci budżetowi

### 9.1. Rola

Po wykonaniu gratisów system analizuje pozostałych kandydatów i wybiera tylko takich, których dodanie zmniejsza bieżące `error(x)`.

Coverage nie jest celem samym w sobie.

### 9.2. Warunek sensowności

Jeżeli po gratisach istnieje deficyt względem `G(x)`, ale żaden kandydat nie zmniejsza `|H(x)-G(x)|`, nie wybiera się żadnego kandydata budżetowego.

### 9.3. Tryb iteracyjny

Dobór budżetowy odbywa się iteracyjnie:

1. wybór najlepszego kandydata według skonfigurowanej polityki,
2. przeliczenie realnego `marginal_gain`,
3. aktualizacja `H(x)` i `error(x)`,
4. przyjęcie tylko wtedy, gdy błąd maleje,
5. ponowna ocena pozostałych kandydatów na zaktualizowanym stanie.

Nie wolno wybierać pakietu kandydatów hurtowo bez rekalkulacji stanu po każdym kroku.

### 9.4. Polityki wyboru

Core powinien obsługiwać co najmniej:

- politykę opartą na `alignment_confidence`,
- politykę opartą na najlepszym dopasowaniu do brakującego budżetu pokrycia,
- politykę mieszaną z wagami konfigurowanymi eksperymentalnie.

Konkretna funkcja rankingowa należy do konfiguracji eksperymentu.

## 10. Future target exposure

### 10.1. Intuicja

`future_target_exposure` jest metryką pomocniczą mierzącą, jak bardzo wprowadzenie nowych lematów zużywa potencjał przyszłej targetyzacji.

Cel:

- nie zużywać zbyt wcześnie bardzo częstych lematów,
- kontrolować tempo oswajania leksyki,
- ograniczać skoki poznawcze na początku tekstu.

### 10.2. Zakres

Metrykę liczy się wyłącznie dla `new_target_lemmas`.

### 10.3. Definicja kandydata

`candidate_future_target_exposure(c, t) = sum(future_target_exposure(l, t) for l in new_target_lemmas(c))`

Metryka może działać jako:

- tiebreaker,
- składnik score budżetowego,
- miękkie ograniczenie selekcyjne.

Sposób liczenia `future_target_exposure` zależy od modelu korpusu i należy do `book_profile` albo eksperymentu, nie do core.

## 11. Alignment confidence

### 11.1. Wymóg porównywalności

Kandydaci różnych typów mogą mieć różnie liczony score alignmentowy, ale ich `alignment_confidence` musi być możliwie porównywalny między typami.

### 11.2. Wymaganie kontraktowe

Dla każdego typu kandydata musi być jawnie opisane:

- jak liczony jest `alignment_confidence`,
- z jakich składowych korzysta,
- jak wynik jest skalowany,
- czy i jak jest kalibrowany między typami.

Opis ten należy do `language_pair_profile` oraz specyfikacji alignmentu.

## 12. Algorytm kroku hybrydyzacji

Dla każdej bieżącej jednostki wykonawczej po stronie `source`:

1. pobierz wszystkich kandydatów przypisanych do tej jednostki,
2. odfiltruj kandydatów poniżej `min_alignment_confidence`,
3. wyznacz pulę gratisową,
4. zbuduj deterministyczną unię gratisów,
5. zaktualizuj stan po gratisach,
6. oblicz `error(x)`,
7. iteracyjnie dobieraj kandydatów budżetowych, o ile zmniejszają błąd,
8. zapisz decyzję wykonawczą do `hybridization_plan`.

## 13. Produkt polityki

`hybridization_plan` musi być jawny i renderowalny. Minimalnie powinien zawierać:

- `metadata`
- `source_lang`
- `target_lang`
- `reader_model_id`
- `curve_spec`
- `paragraph_decisions` lub ogólniej `unit_decisions`
- `selected_candidates`
- `intro_annotations`
- `lemma_index`
- `diagnostics`

Każda decyzja wykonawcza musi być odtwarzalna bez uruchamiania ponownie logiki selekcyjnej.

## 14. Zakres core vs profile

Do core należą:

- definicja osi źródłowej,
- definicje `g(x)`, `G(x)`, `H(x)` i `error(x)`,
- semantyka gratis/budżet,
- logika `marginal_gain`,
- kontrakt `hybridization_plan`.

Poza core pozostają:

- tokenizacja, lematyzacja i POS-tagging,
- definicja similarity,
- kalibracja `alignment_confidence`,
- typografia i styl renderowania,
- heurystyki specyficzne dla książki,
- ustawienia pierwszego wdrożenia "Szwejk".

## 15. Pierwsze wdrożenie: Szwejk

Pierwszym profilem wdrożeniowym systemu jest książka "Szwejk". To wdrożenie korzysta z:

- `language_pair_profile`: `pl-cz`,
- `book_profile`: `szwejk`,
- `reader_profile`: model czytelnika dla polskojęzycznego odbiorcy oswajanego z czeskim,
- konfiguracji eksperymentu określającej konkretną funkcję `g(x)` i progi selekcji.

Wiedza specyficzna dla tego wdrożenia nie należy do core i musi być przeniesiona do odpowiednich profili oraz fixture'ów.
