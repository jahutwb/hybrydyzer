# Specyfikacja systemu alignmentu source↔target
## Wersja implementacyjna dla systemu ogólnego

## 1. Cel systemu

System alignmentu ma budować hierarchiczny alignment `source_text` i `target_text`, który zasili późniejszą hybrydyzację.

Wymagania główne:

- pełne pokrycie na poziomie rozdziałów, akapitów i zdań,
- zejście do spanów i tokenów tylko tam, gdzie pewność jest wystarczająca,
- preferencja jakości nad gęstością,
- wynik zapisany jako artefakt strukturalny z metrykami użytecznymi downstream.

To nie jest alignment "dla samego alignmentu". To alignment pod późniejszą hybrydyzację, przypisy i raportowanie.

## 2. Założenia wejściowe

### 2.1. Teksty wejściowe

Wejściem są dwa teksty:

- `source_text`
- `target_text`

oba podzielone na jednostki nadrzędne zdefiniowane przez `book_profile`, zwykle rozdziały.

### 2.2. Założenie nadrzędne

Core dopuszcza, że najwyższy poziom jednostek wykonawczych może być przygotowany ręcznie lub półautomatycznie i przekazany jako wejście.

Przykład pierwszego wdrożenia:

- w "Szwejku" rozdziały są ręcznie dopasowane 1:1 po przycięciu edycyjnym.

To założenie należy do `book_profile`, nie do core.

### 2.3. Różnice strukturalne

Nie wolno zakładać relacji 1:1 poniżej poziomu nadrzędnego.

System musi dopuszczać:

- `1:1`
- `1:n`
- `n:1`
- `n:n`

### 2.4. Monotoniczność

Zakładamy monotoniczność globalną:

- alignment nie cofa się po żadnej osi,
- kolejność jednostek po obu stronach jest zachowana,
- nie wolno tworzyć przecinających się dopasowań.

## 3. Zasady projektowe

### 3.1. Jakość > gęstość

Lepszy jeden poprawny span niż kilka błędnych alignmentów tokenowych.

### 3.2. Span jako podstawowa jednostka

Podstawową jednostką poniżej poziomu zdania jest `span`.

To umożliwia naturalną obsługę:

- token↔token,
- token↔fraza,
- fraza↔token,
- fraza↔fraza.

### 3.3. Hierarchiczność

Alignment jest budowany hierarchicznie:

```text
unit_high → paragraph → sentence → subtree/span → token
```

### 3.4. Niepewność zatrzymuje rekurencję

Jeżeli na danym poziomie system nie jest wystarczająco pewny zgodności struktury, nie schodzi niżej.

### 3.5. Pełne pokrycie tylko na wyższych poziomach

Pełne pokrycie jest wymagane na poziomach:

- jednostka nadrzędna,
- akapit,
- zdanie.

Pełne pokrycie nie jest wymagane na poziomach:

- span,
- token.

## 4. Architektura pipeline'u

### 4.1. Etap 0: preprocessing i segmentacja

Operacje:

- normalizacja whitespace,
- ujednolicenie znaków specjalnych,
- segmentacja na jednostki nadrzędne,
- segmentacja na akapity i zdania,
- zachowanie offsetów znakowych,
- stabilne identyfikatory wszystkich jednostek.

Minimalny kontrakt każdej jednostki:

- `id`
- `parent_id`
- `text_raw`
- `text_norm`
- `char_start`
- `char_end`
- `token_count`

Szczegóły segmentacji należą do `language_pair_profile` i `book_profile`.

### 4.2. Etap 1: alignment jednostek blokowych

W obrębie jednej pary jednostek nadrzędnych budujemy pełnopokrywający, monotoniczny alignment bloków akapitowych lub równoważnych.

Domyślnie system powinien obsługiwać grupowania:

- `(1,1)`
- `(1,2)`
- `(2,1)`
- `(2,2)`

Większe grupowania mogą być włączane eksperymentalnie.

### 4.3. Dynamic programming

Stan:

`dp[i][j]` = najlepszy koszt dojścia po zużyciu pierwszych `i` bloków `source` i pierwszych `j` bloków `target`.

Koszt ruchu:

`cost = -block_score + grouping_penalty`

`grouping_penalty` należy do konfiguracji eksperymentu.

### 4.4. Etap 2: alignment zdań

Wewnątrz dopasowanych bloków wykonywany jest analogiczny alignment zdań z zachowaniem monotoniczności.

### 4.5. Etap 3: alignment spanów i tokenów

Wewnątrz dopasowanych zdań system schodzi niżej tylko wtedy, gdy sygnały jakości przekraczają progi zejścia.

Niepewność kończy rekurencję i skutkuje pozostaniem na wyższym poziomie.

## 5. Metryki alignmentowe

Core definiuje klasy metryk, ale nie implementuje ich językowo.

### 5.1. Metryki długości

System powinien wspierać:

- `length_ratio_chars`
- `length_ratio_tokens`
- `sentence_count_ratio`

Każda z tych metryk jest sygnałem pomocniczym do DP i filtracji kandydatów.

### 5.2. Metryki leksykalne

System powinien wspierać:

- `lexical_coverage_source2target`
- `lexical_coverage_target2source`
- `lexical_coverage_bidirectional`

Definicja semantyczna:

- mierzą pokrycie lematów po obu stronach przez wiarygodne odpowiedniki,
- nie oznaczają zwykłej identyczności form.

Funkcja `dictionary_match` należy do `language_pair_profile`.

### 5.3. Anchory i encje

System powinien wspierać metryki anchorowe:

- `named_entity_overlap`
- `number_overlap`
- `rare_lemma_overlap`
- `anchor_overlap`

Sposób ekstrakcji encji, normalizacji liczb i wyboru rzadkich lematów należy do profili i eksperymentu.

### 5.4. Metryki semantyczne

System powinien wspierać:

- `embedding_similarity`
- inne adaptery similarity udostępnione przez `language_pair_profile`.

### 5.5. Prior pozycyjny

System może stosować `position_prior` jako miękki prior sekwencyjny. Nie może on dominować sygnałów tekstowych.

## 6. `dictionary_match`

Core wymaga, aby `dictionary_match(source_lemma, target_lemma)` był interfejsem wielowarstwowym, a nie prostym exact lookup.

Minimalna kolejność logiki:

1. exact dictionary match,
2. normalized dictionary match,
3. soft cognate fallback,
4. inne adaptery profilu pary językowej.

Soft cognate fallback musi wymagać jednocześnie:

- podobieństwa formy,
- zgodności semantycznej lub embeddingowej.

Sama odległość edycyjna nie wystarcza.

## 7. Score alignmentowy

Każdy poziom alignmentu powinien mieć jawnie zdefiniowany score złożony z:

- sygnałów długościowych,
- sygnałów leksykalnych,
- sygnałów anchorowych,
- sygnałów semantycznych,
- ewentualnych priorów sekwencyjnych.

Wagi nie należą do core. Należą do `language_pair_profile` i konfiguracji eksperymentu.

## 8. Artefakt alignmentu

Artefakt alignmentu musi być wystarczający dla:

- polityki hybrydyzacji,
- systemu przypisów,
- raportowania,
- debugowania jakości alignmentu.

Minimalnie powinien zawierać:

- listę jednostek źródłowych i docelowych,
- relacje alignmentowe między poziomami,
- kandydatów do hybrydyzacji,
- metryki i komponenty score,
- flagi zatrzymania rekurencji,
- informacje o poziomie granularności.

### 8.1. Kontrakt kandydata alignmentowego

Minimalny `alignment_candidate`:

```json
{
  "candidate_id": "c_000123",
  "candidate_type": "span",
  "source_unit_ids": ["s_0001"],
  "target_unit_ids": ["t_0001"],
  "source_span": {
    "char_start": 0,
    "char_end": 10
  },
  "target_span": {
    "char_start": 0,
    "char_end": 8
  },
  "alignment_confidence": 0.91,
  "score_components": {
    "embedding_similarity": 0.94
  },
  "target_surface_text": "...",
  "target_lemmas": []
}
```

## 9. Zakres core vs profile

Do core należą:

- monotoniczny alignment hierarchiczny,
- wymóg pełnego pokrycia na wyższych poziomach,
- definicja DP i klas metryk,
- kontrakt artefaktu alignmentu.

Do `language_pair_profile` należą:

- tokenizer,
- sentence segmenter,
- lematyzator,
- POS-tagger,
- `dictionary_match`,
- embeddingi i similarity,
- ekstrakcja encji i liczb,
- progi zejścia na niższe poziomy.

Do `book_profile` należą:

- mapa jednostek nadrzędnych,
- ręczne przycięcia i wyjątki edycyjne,
- override'y alignmentowe dla konkretnego wydania.

Do konfiguracji eksperymentu należą:

- wagi score'ów,
- `grouping_penalty`,
- włączone typy ruchów,
- progi akceptacji i zejścia rekurencyjnego.

## 10. Pierwsze wdrożenie: Szwejk

Pierwszy deployment systemu wykorzystuje:

- `language_pair_profile = pl-cz`,
- `book_profile = szwejk`,
- ręczne mapowanie rozdziałów i przycięcie materiału do wspólnego zakresu.

Te założenia mają zostać zapisane w profilach i fixture'ach, a nie w kontrakcie silnika alignmentu.
