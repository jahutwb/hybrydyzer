# Specyfikacja renderera dokumentu hybrydowego
## Wersja implementacyjna dla systemu ogólnego

## 1. Rola renderera

Renderer jest warstwą deterministyczną downstreamową, która materializuje:

- `source_text`
- `hybridization_plan`
- `notes_glossary_plan`
- konfigurację renderowania

w gotowy dokument wyjściowy, np. LaTeX/PDF/HTML.

Renderer nie podejmuje decyzji lingwistycznych. Wykonuje plan.

## 2. Miejsce w pipeline

```text
source_text + target_text
→ alignment_artifact
→ hybridization_plan
→ notes_glossary_plan
→ renderer
→ rendered_document
```

## 3. Zasady projektowe

### 3.1. Oś źródłowa

Jedyną osią odniesienia renderera jest tekst źródłowy.

Na osi źródłowej zakotwiczone są:

- `source_span` kandydatów,
- kolejność tekstu,
- miejsca introdukcji,
- pokrycie i segmentacja wykonawcza.

### 3.2. Brak mutowania "na żywym stringu"

Renderer nie działa przez kolejne podmiany w już zmodyfikowanym stringu. Pracuje na stabilnych zakresach osi źródłowej i składa wynik z modelu pośredniego.

### 3.3. Determinizm i brak zgadywania

Jeżeli wejście nie zawiera informacji potrzebnej do wykonania renderu, renderer zgłasza błąd walidacji. Nie rekonstruuje:

- zakresów podmian,
- miejsc introdukcji,
- typów przypisów,
- konfliktów overlapów.

## 4. Cele renderera

Renderer ma:

1. złożyć końcowy tekst hybrydowy na osi źródłowej,
2. zachować strukturę książki lub dokumentu,
3. wstawić wyróżnienia i anchory przypisów,
4. wygenerować przypisy oraz słowniczek końcowy.

Raportowanie nie należy do renderera.

## 5. Wejścia renderera

Minimalne wejścia:

1. `source_document.json`
2. `target_document.json`
3. `hybridization_plan.json`
4. `notes_glossary_plan.json`
5. `renderer_config.yaml`
6. szablon wyjściowy, np. `template.tex`

### 5.1. Rola plików

`source_document.json` jest źródłem prawdy dla:

- struktury dokumentu,
- kolejności jednostek,
- tekstu bazowego,
- stabilnych identyfikatorów.

`target_document.json` dostarcza materiał docelowy do walidacji i debugowania.

`hybridization_plan.json` jest głównym kontraktem wykonawczym.

`notes_glossary_plan.json` jest kontraktem wykonawczym przypisów i słowniczka.

`renderer_config.yaml` zawiera wyłącznie decyzje techniczne i typograficzne.

## 6. Kontrakt danych wejściowych

### 6.1. Minimalny kontrakt `source_document.json`

Każda jednostka nadrzędna musi mieć:

- `id`
- `index`
- `title`
- `paragraphs`

Każdy akapit musi mieć:

- `id`
- `index`
- `text`
- `sentences`

Każde zdanie musi mieć:

- `id`
- `index`
- `text`

Nazwy poziomów mogą być mapowane przez `book_profile`, ale renderer musi widzieć jawne, stabilne ID oraz porządek.

### 6.2. Minimalny kontrakt `hybridization_plan.json`

Minimalny kształt:

```json
{
  "metadata": {},
  "source_lang": "pl",
  "target_lang": "cs",
  "unit_decisions": [],
  "selected_candidates": [],
  "intro_annotations": [],
  "lemma_index": []
}
```

Każdy `selected_candidate` musi zawierać co najmniej:

- `candidate_id`
- `candidate_type`
- `source_unit_id` lub `source_unit_ids`
- `source_span`
- `covered_source_positions`
- `target_surface_text`
- `target_lemmas`
- `alignment_confidence`
- `selection_mode` (`free` albo `budget`)
- `application_order`

Każdy `intro_annotation` musi wskazywać jedno konkretne wystąpienie w `target_surface_text`.

### 6.3. Minimalny kontrakt `notes_glossary_plan.json`

Minimalny kształt:

```json
{
  "footnotes": [],
  "glossary": []
}
```

Każdy przypis musi zawierać:

- `note_id`
- `candidate_id`
- `source_unit_id`
- `anchor`
- `note_type`
- `target_fragment`
- `target_bold_spans`
- `source_literal_fragment`

## 7. Walidacja wejścia

Renderer musi wykonać:

- walidację strukturalną,
- walidację referencyjną,
- walidację renderowalności.

### 7.1. Walidacja strukturalna

Sprawdza:

- obecność wymaganych pól,
- zgodność typów,
- unikalność identyfikatorów.

### 7.2. Walidacja referencyjna

Sprawdza:

- istnienie wszystkich `source_unit_id`,
- istnienie `candidate_id` użytych przez przypisy,
- spójność `intro_id`, `note_id` i `lemma_index`.

### 7.3. Walidacja renderowalna

Renderer odrzuca plan, jeśli:

- dwa kandydaty konfliktują na tej samej części osi źródłowej,
- `intro_annotation` wskazuje miejsce poza renderowanym fragmentem,
- bold span wychodzi poza granice segmentu,
- kolejność aplikacji nie jest deterministyczna.

## 8. Model pośredni renderera

Renderer musi budować pośredni model dokumentu:

```text
Document
├─ Units
├─ Paragraphs
├─ RenderSegments
├─ Footnotes
└─ Glossary
```

### 8.1. `RenderSegment`

Podstawową jednostką składu jest `RenderSegment`.

Minimalne pola:

- `segment_id`
- `source_unit_id`
- `source_range`
- `surface_text`
- `language_mode`
- `style_flags`
- `origin_type`
- `candidate_id`
- `intro_id`
- `note_id`

`language_mode` i `origin_type` są pojęciami technicznymi renderera. Ich semantyka nie zależy od konkretnej pary językowej.

## 9. Typografia i output

Renderer może obsługiwać wiele backendów wyjściowych, ale każdy backend musi wykonywać ten sam model logiczny.

To oznacza:

- wspólny model danych,
- osobne adaptery serializacji, np. LaTeX, HTML.

Typografia nie należy do core. Należy do:

- `renderer_config`,
- `language_pair_profile`,
- `book_profile`.

## 10. Zakres core vs profile

Do core należą:

- zasada wykonania planu bez zgadywania,
- model pośredni dokumentu,
- kontrakty wejściowe renderera,
- walidacja renderowalna.

Do `language_pair_profile` należą:

- domyślne makra typograficzne zależne od języków,
- reguły dzielenia wyrazów,
- konwencje cytowania i przypisów,
- locale dla sortowania i składu.

Do `book_profile` należą:

- struktura części, rozdziałów i nagłówków,
- wyjątki składu konkretnego wydania,
- elementy frontmatter/backmatter specyficzne dla książki.

Do konfiguracji eksperymentu należą:

- wybór backendu wyjściowego,
- tryb walidacji,
- przełączniki debugowania,
- włączanie lub wyłączanie niektórych warstw pomocniczych.

## 11. Pierwsze wdrożenie: Szwejk

Pierwsza implementacja renderera może nadal używać LaTeX i szablonu dla "Szwejka", ale:

- LaTeX nie jest założeniem core,
- struktura "Szwejka" nie jest założeniem core,
- nazwy plików typu `pl_szwejk.json` i `cs_szwejk.json` powinny zostać zastąpione ogólnym kontraktem `source_document.json` i `target_document.json`, a profile wdrożeniowe mogą mapować je na konkretne artefakty projektu.
