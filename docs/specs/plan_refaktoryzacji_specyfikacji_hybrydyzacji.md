# Plan refaktoryzacji specyfikacji hybrydyzacji
## A. Krótki plan refaktoryzacji specyfikacji

### 1. Polityka hybrydyzacji

Co trzeba zmienić:

- usunąć nazwy domenowe zależne od PL→CZ,
- uczynić `g(x)` funkcją pierwotną, a `G(x)` funkcją pochodną wprost w kontrakcie,
- zastąpić akapity o "czeskości" pojęciem `target exposure`,
- zdefiniować produkt polityki jako ogólny `hybridization_plan`.

Co zostaje:

- oś odniesienia po stronie tekstu źródłowego,
- `H(x)` jako rzeczywisty stan pokrycia,
- `error(x) = |H(x) - G(x)|`,
- osobne tryby `free` i `budget`,
- liczenie przez `marginal_gain`, a nie nominal coverage.

Co przenieść do profili:

- definicję POS-ów treściowych,
- sposób liczenia familiarity,
- kalibrację `alignment_confidence`,
- model `future_target_exposure`.

Jakie nazwy uogólnić:

- `CoveredPL` → `CoveredSource`
- `FamiliarLemmasCZ` → `FamiliarTargetLemmas`
- `CurrentProgressPL` → `CurrentProgressSource`
- `czeskość` → `target exposure`

### 2. Przypisy i słowniczek

Co trzeba zmienić:

- zastąpić `lemma_cz` i `polish_similarity` nazwami ogólnymi,
- opisać similarity jako kontrakt adaptera pary językowej,
- uogólnić struktury `footnotes` i `glossary`.

Co zostaje:

- trigger przypisu przy pierwszym oswojeniu lematu,
- jedno miejsce introdukcji,
- typy `standard` i `idiomatic`,
- słowniczek generowany z `lemma_index`.

Co przenieść do profili:

- translację lematyczną,
- similarity i progi przypisów,
- reguły idiomatyczności,
- sortowanie i headwordy,
- wyjątki specyficzne dla książki.

Jakie nazwy uogólnić:

- `lemma_cz` → `target_lemma`
- `note_literal_pl` → `source_literal_fragment`
- `note_translation_pl` → `source_translation_fragment`
- `polish_similarity_score` → `similarity_score`

### 3. Alignment

Co trzeba zmienić:

- usunąć zaszyte założenie PL↔CZ jako modelu podstawowego,
- wynieść tokenizer, lematyzator, similarity i `dictionary_match` do `language_pair_profile`,
- zapisać rozdziałowe 1:1 jako przypadek `book_profile`, nie jako regułę systemową.

Co zostaje:

- hierarchiczność,
- monotoniczność,
- jakość ponad gęstością,
- span jako podstawowa jednostka,
- pełne pokrycie tylko na wyższych poziomach.

Co przenieść do profili:

- segmentacja,
- ekstrakcja encji,
- liczby słowne,
- embeddingi,
- soft cognate rules,
- ręczne mapowanie jednostek dla "Szwejka".

Jakie nazwy uogólnić:

- `pl_span` → `source_span`
- `cz_span` → `target_span`
- `lexical_coverage_pl2cz` → `lexical_coverage_source2target`

### 4. Renderer

Co trzeba zmienić:

- zastąpić kontrakty `pl_szwejk.json` i `cs_szwejk.json` kontraktami ogólnymi `source_document.json` i `target_document.json`,
- oddzielić backend wyjściowy od logiki renderera,
- wynieść typografię do configów i profili.

Co zostaje:

- renderer jako warstwa wykonawcza bez inteligencji lingwistycznej,
- oś odniesienia po stronie tekstu źródłowego,
- walidacja renderowalna,
- model pośredni dokumentu.

Co przenieść do profili:

- makra i locale,
- styl przypisów,
- struktura książki,
- wyjątki edycyjne.

Jakie nazwy uogólnić:

- `pl_source_span` → `source_span`
- `cz_text` → `target_surface_text`
- `paragraph_decisions` → `unit_decisions`

### 5. Raportowanie

Co trzeba zmienić:

- zastąpić pola o "czeskości" terminologią `target exposure`,
- uogólnić agregację po rozdziałach do agregacji po jednostkach nadrzędnych,
- zachować nazwy projektowe tylko jako etykiety prezentacyjne.

Co zostaje:

- wykres `G(x)` vs `H(x)`,
- error curve,
- wkład typów kandydatów liczony przez `marginal_gain`,
- rozdział `free` vs `budget`,
- wzrost znajomości lematów.

Co przenieść do profili:

- etykiety lokalizowane,
- nazwy jednostek książki,
- dodatkowe przekroje raportowe.

Jakie nazwy uogólnić:

- `final_czechness` → `final_target_exposure`
- `chapter_stats` → `unit_stats`
- `czechness per chapter` → `target exposure per unit`

## B. Uogólnione wersje specyfikacji

Zostały przygotowane jako osobne dokumenty:

- [specyfikacja_polityki_hybrydyzacji_source_target_md.md](/home/jahu/PycharmProjects/hybrydyzer/specyfikacja_polityki_hybrydyzacji_source_target_md.md)
- [specyfikacja_przypisow_i_slowniczka_source_target.md](/home/jahu/PycharmProjects/hybrydyzer/specyfikacja_przypisow_i_slowniczka_source_target.md)
- [specyfikacja_systemu_alignmentu_source_target.md](/home/jahu/PycharmProjects/hybrydyzer/specyfikacja_systemu_alignmentu_source_target.md)
- [specyfikacja_renderera_dokumentu_hybrydowego.md](/home/jahu/PycharmProjects/hybrydyzer/specyfikacja_renderera_dokumentu_hybrydowego.md)
- [specyfikacja_systemu_raportowania_hybrydyzacji_source_target.md](/home/jahu/PycharmProjects/hybrydyzer/specyfikacja_systemu_raportowania_hybrydyzacji_source_target.md)

## C. Jawne decyzje architektoniczne

### Core

Do core należą:

- model pojęciowy `source_lang` / `target_lang`,
- definicje `g(x)`, `G(x)`, `H(x)` oraz `error(x)`,
- oś odniesienia po stronie tekstu źródłowego,
- definicja `marginal_gain`,
- semantyka selekcji `free` i `budget`,
- kontrakty artefaktów:
  - `alignment_artifact`
  - `hybridization_plan`
  - `notes_glossary_plan`
  - `report.json`
- walidacja renderowalna,
- model pośredni renderera.

### `language_pair_profile`

Do `language_pair_profile` należą:

- tokenizer i segmenter zdań,
- lematyzator i POS-tagger,
- similarity scoring,
- `dictionary_match`,
- soft cognate rules,
- embeddingi,
- ekstrakcja encji i liczb,
- progi i polityki przypisów zależne od pary językowej,
- `display_sort_key`,
- locale i defaulty typograficzne zależne od języków.

### `reader_profile`

Do `reader_profile` należą:

- model znajomości języka docelowego na starcie,
- progi familiarity,
- polityka agresywności przypisów,
- preferencje gęstości nowości leksykalnych,
- ewentualne poziomy trudności.

### `book_profile`

Do `book_profile` należą:

- mapa struktury książki i jednostek nadrzędnych,
- ręczne mapowania i przycięcia edycyjne,
- wyjątki alignmentowe i renderowe,
- suppressions i override'y przypisów,
- elementy frontmatter/backmatter,
- fixture'y i przykłady pierwszego wdrożenia "Szwejk".

### Konfiguracje eksperymentu

Do configów eksperymentu należą:

- wybór funkcji `g(x)` i jej parametrów,
- tryb dostarczania `G(x)` tylko jeśli jawnie dozwolony,
- wagi score'ów alignmentowych,
- `grouping_penalty`,
- progi akceptacji i rekurencji,
- polityka rankingowa kandydatów budżetowych,
- backend renderera,
- tryb walidacji,
- poziom szczegółowości raportu.

## D. Miejsca wymagające decyzji człowieka

### 1. Definicja jednostki wykonawczej polityki

Problem:

- obecna specyfikacja zakłada ewaluację głównie na końcach akapitów.

Możliwe interpretacje:

- akapit pozostaje jedyną jednostką wykonawczą,
- jednostka wykonawcza staje się konfigurowalna per `book_profile`,
- polityka działa na akapitach, ale raport może agregować inaczej.

Rekomendacja:

- zachować akapit jako domyślną jednostkę wykonawczą w core, ale dopuścić jawnie inne segmenty z `book_profile`.

### 2. Status gotowego `G(x)` w eksperymentach

Problem:

- semantyka systemu mówi, że pierwotne jest `g(x)`, ale część eksperymentów może chcieć dostarczać od razu `G(x)`.

Możliwe interpretacje:

- całkowity zakaz dostarczania `G(x)`,
- dopuszczenie tylko `G(x)`,
- `G(x)` dopuszczone wyłącznie jako jawny override eksperymentalny.

Rekomendacja:

- dopuścić gotowe `G(x)` tylko w trybie eksperymentalnym z wyraźnym oznaczeniem w metadanych planu.

### 3. Model `future_target_exposure`

Problem:

- obecna intuicja jest jasna, ale brak formalnego modelu danych i źródła statystyk.

Możliwe interpretacje:

- liczyć na podstawie częstotliwości w obrębie książki,
- liczyć na podstawie częstotliwości w zewnętrznym korpusie,
- liczyć hybrydowo.

Rekomendacja:

- w pierwszej implementacji użyć częstości w obrębie `book_profile`, a interfejs zostawić otwarty na zewnętrzny korpus.

### 4. Zakres `reader_profile`

Problem:

- nie jest jeszcze jednoznaczne, czy profil czytelnika ma tylko parametry progowe, czy również dynamiczny model uczenia.

Możliwe interpretacje:

- statyczny profil parametrów,
- dynamiczny model aktualizowany po każdym kroku,
- dwa tryby współistniejące.

Rekomendacja:

- wdrożyć najpierw statyczny profil z jawnym stanem `FamiliarTargetLemmas`; dynamiczne rozszerzenia odłożyć na kolejny etap.

### 5. Idiomatyczność przypisów

Problem:

- obecna heurystyka jest intuicyjna, ale nie ma jeszcze zamkniętego kontraktu klasyfikatora.

Możliwe interpretacje:

- heurystyka regułowa,
- klasyfikator modelowy,
- ręczne override'y w `book_profile`.

Rekomendacja:

- zacząć od heurystyki regułowej w `language_pair_profile` z możliwością ręcznego override'u w `book_profile`.

### 6. Poziom ogólności renderer backendów

Problem:

- pierwsza implementacja jest LaTeX-owa, ale architektura ma być ogólna.

Możliwe interpretacje:

- core renderera nadal sprzężony z LaTeX,
- wspólny model logiczny i osobne backendy,
- osobne renderery per backend bez wspólnego modelu.

Rekomendacja:

- przyjąć wspólny model logiczny renderera i osobne adaptery backendów; LaTeX jako pierwszy adapter.
