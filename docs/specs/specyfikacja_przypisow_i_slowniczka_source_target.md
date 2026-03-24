# Specyfikacja przypisów i słowniczka source→target
## Wersja implementacyjna dla systemu ogólnego

## 1. Cel systemu

System przypisów i słowniczka:

- wspiera rozumienie nowych lematów `target_lang`,
- działa synchronicznie z planem hybrydyzacji,
- minimalizuje ingerencję w lekturę,
- uczy przez kontekst alignmentowy, a nie przez słownik definicyjny.

Jest to warstwa interpretacyjna nad:

- `alignment_artifact`,
- `hybridization_plan`.

System nie podejmuje niezależnych decyzji o hybrydyzacji. Materializuje informacje o introdukcjach lematów i ich objaśnieniach.

## 2. Miejsce w pipeline

```text
alignment_artifact
→ hybridization_plan
→ notes_glossary_plan
→ renderer
```

## 3. Wejścia i kontrakt

System przypisów korzysta z:

- pełnego artefaktu alignmentu,
- `hybridization_plan`, w szczególności:
  - `selected_candidates`,
  - `unit_decisions`,
  - `intro_annotations`,
  - `lemma_index`.

Wymaganie core:

- przypis jest pochodną planu hybrydyzacji,
- słowniczek jest pochodną planu hybrydyzacji i indeksu lematów,
- renderer nie może rekonstruować tych decyzji samodzielnie.

## 4. Trigger przypisu

Przypis powstaje w momencie oswojenia lematu docelowego, tj. gdy:

- lemat po raz pierwszy trafia do `FamiliarTargetLemmas`,
- dzieje się to przez konkretny `selected_candidate`,
- miejsce introdukcji jest zapisane w `intro_annotations`.

### 4.1. Jedno miejsce introdukcji

Jeżeli lemat występuje wielokrotnie we fragmencie przyjętego kandydata:

- przypis jest przypinany do jednego, jawnie wskazanego wystąpienia,
- tylko to wystąpienie jest wyróżniane w tekście głównym.

## 5. Decyzja: czy przypis jest potrzebny

Decyzja o potrzebie przypisu jest oparta na `cross_lingual_similarity` liczonym na poziomie lematu lub wystąpienia.

Core wymaga tylko następującej semantyki:

- wysoka podobność do formy źródłowej może zwalniać z przypisu,
- niska podobność wymaga przypisu,
- źródło similarity musi być zapisane jawnie w planie.

### 5.1. Dwa tryby oceny similarity

Tryb A:

- istnieje alignment na poziomie wystąpienia lub tokenu,
- similarity pochodzi bezpośrednio z alignmentu.

Tryb B:

- brak alignmentu wystąpienia,
- similarity jest liczone przez translację lematyczną lub inny adapter pary językowej.

### 5.2. Kontrakt decyzyjny

System musi wspierać próg:

- `similarity >= threshold_no_note` → brak przypisu,
- `similarity < threshold_no_note` → przypis wymagany.

Sposób liczenia similarity należy do `language_pair_profile`.

## 6. Struktura przypisu

Przypis ma jedną z dwóch form logicznych:

- `standard`: fragment targetowy i ekwiwalent źródłowy,
- `idiomatic`: fragment targetowy, tłumaczenie dosłowne i przekład użyty w tekście źródłowym.

Core nie definiuje konkretnego języka etykiet. Definiuje jedynie pola semantyczne.

## 7. Wybór fragmentu przypisu

Dla danego miejsca introdukcji system:

1. znajduje wszystkie alignmenty zawierające to konkretne wystąpienie,
2. rozważa poziomy `token`, `span`, `subtree`, `sentence` lub inne dostępne w artefakcie,
3. wybiera alignment o najwyższym `alignment_confidence`, który nadal obejmuje dane wystąpienie.

Jeżeli nie istnieje wiarygodny alignment lokalny, system może użyć fallbacku z `language_pair_profile`, ale musi oznaczyć to w artefakcie.

## 8. Boldowanie i anchory

### 8.1. Tekst główny

W tekście głównym wyróżniane jest wyłącznie wystąpienie wskazane przez `intro_annotation`.

### 8.2. Przypis

Przypis może obejmować większy fragment niż pojedynczy token, ale wyróżnienie musi wskazywać to samo wystąpienie lematyczne, które jest introdukcją w tekście głównym.

## 9. Typy przypisów

### 9.1. `standard`

Używany wtedy, gdy alignment lokalny jest stabilny i nie ma potrzeby rozbijania znaczenia na warstwę literalną i idiomatyczną.

### 9.2. `idiomatic`

Używany wtedy, gdy:

- similarity lokalna jest niska,
- alignment tokenowy jest słaby lub nie istnieje,
- istnieje wiarygodny alignment na wyższym poziomie,
- profil językowy klasyfikuje przypadek jako idiomatyczny lub luźny translacyjnie.

Klasyfikacja idiomatyczności należy do `language_pair_profile`.

## 10. Artefakt `notes_glossary_plan`

Minimalna struktura:

```json
{
  "metadata": {},
  "source_lang": "pl",
  "target_lang": "cs",
  "footnotes": [],
  "glossary": []
}
```

### 10.1. `footnotes`

Minimalny kontrakt wpisu:

```json
{
  "note_id": "n_000123",
  "target_lemma": "lemma",
  "source_unit_id": "p_000045",
  "candidate_id": "c_000123",
  "anchor": {
    "intro_id": "intro_0001"
  },
  "note_type": "standard",
  "target_fragment": "...",
  "target_bold_spans": [],
  "source_literal_fragment": "...",
  "source_translation_fragment": null,
  "alignment_level": "span",
  "alignment_confidence": 0.92,
  "similarity_score": 0.34,
  "similarity_source": "token_alignment"
}
```

Pola nazewnicze typu `target_lemma` i `source_literal_fragment` należą do core. Język wyświetlania należy do renderera i profili.

### 10.2. `glossary`

Minimalny kontrakt wpisu:

```json
{
  "target_lemma": "lemma",
  "headword_target_display": "...",
  "headword_source_display": "...",
  "display_sort_key": "...",
  "first_intro_id": "intro_0001",
  "first_note_id": "n_000123",
  "pos": "VERB",
  "all_surface_forms_target": []
}
```

## 11. Generowanie słowniczka

Słowniczek jest generowany z `lemma_index`, a nie bezpośrednio z aktualnego stanu `FamiliarTargetLemmas`.

Pipeline wyboru headwordu:

1. słownik lub adapter pary językowej,
2. fallback do lematyzowanej formy docelowej,
3. fallback do pierwszej formy powierzchniowej.

Sortowanie musi korzystać z jawnego `display_sort_key`, generowanego przez `language_pair_profile`.

## 12. Zakres core vs profile

Do core należą:

- moment tworzenia przypisu,
- zależność przypisu od `intro_annotations`,
- kontrakt `notes_glossary_plan`,
- rozróżnienie `standard` vs `idiomatic`,
- zależność słowniczka od `lemma_index`.

Do `language_pair_profile` należą:

- similarity i progi braku przypisu,
- translacja lematyczna fallbackowa,
- klasyfikacja idiomatyczności,
- generowanie `display_sort_key`,
- reguły doboru headwordów.

Do `book_profile` należą:

- wyjątki edycyjne,
- ręczne nadpisania przypisów,
- komentarze lub suppressions specyficzne dla wydania.

Do `reader_profile` należą:

- progi agresywności przypisów,
- opcjonalna polityka ukrywania łatwych kognatów,
- preferencje gęstości przypisów.

## 13. Pierwsze wdrożenie: Szwejk

Pierwsze wdrożenie nadal dotyczy "Szwejka". W tym wdrożeniu:

- `language_pair_profile` definiuje PL↔CZ similarity, translację i sortowanie,
- `book_profile` zawiera wyjątki edycyjne dla "Szwejka",
- fixture'y i przykłady mogą nadal używać nazw własnych i przykładów z "Szwejka",
- żaden z tych elementów nie należy do kontraktu core.
