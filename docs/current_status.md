# Current Status

Ten dokument jest roboczym handoffem implementacyjnym dla kolejnych agentów pracujących w repo `hybrydyzer`.

Stan opisuje repo po wdrożeniu fundamentów ingest/preprocess/alignment dla pierwszego deploymentu:

- `language_pair_profile = pl-cs`
- `book_profile = szwejk`

Core ma nadal pozostać ogólny dla `source_lang -> target_lang`.

## Stan na teraz

Pełny alignment wspólnego korpusu Szwejka został wygenerowany.

- wynikowy artifact:
  - `/tmp/hybrydyzer_full_book_alignment/full_book_alignment.json`
- rozmiar:
  - `311M`
- checkpointy per rozdział:
  - `/tmp/hybrydyzer_full_book_alignment/work/alignment_checkpoints/`
- końcowy stan runu:
  - `29/29` rozdziałów
  - paragraph + sentence + span + token
  - `language_pair_profile = pl-cs`
  - `book_profile = szwejk`

To oznacza, że następny agent nie musi już domykać alignmentu. Może wejść bezpośrednio w etap hybrydyzacji, wykorzystując gotowy artifact.

## Co już działa

### Ingest i preprocess

- Parser EPUB działa i buduje `source_manifest` oraz `parsed_corpus_snapshot`.
- `raw_texts/` pozostaje źródłem pierwotnym.
- `corpus/` pozostaje snapshotem po ingest/preprocess.
- `book_profile/szwejk` przycina korpus do rzeczywiście wspólnego zakresu paralelnego.
- Dla Szwejka zakres wspólny kończy się po stronie polskiej na rozdziale 29, akapit 393.

### Profile i zasoby językowe

- Działa `book_profile` dla Szwejka.
- Działa `language_pair_profile` dla `pl-cs`.
- Działa lokalny słownik lemma↔lemma dla `pl-cs`, zbudowany z Kaikki/Wiktionary.
- Lematy i analiza składniowa są liczone przez `Stanza`.

### Backend analizy tekstu

- Działa wspólny backend analizy tekstu oparty o `Stanza`.
- Cache jest po `(lang, text)`.
- Backend zwraca:
  - tokeny
  - granice zdań
  - lemma
  - POS
  - relacje zależności
  - indeks head tokenu
  - cechy morfologiczne
  - tokenową polaryzację negacji

To jest podstawa zarówno dla `lexical_coverage`, jak i dla głębszego alignmentu `sentence -> span -> token`.

### Alignment

Hierarchia jest już wykonawczo podłączona:

- `paragraph`
- `sentence`
- `span`
- `token`

Artifact alignmentu przenosi teraz jawnie dane obu stron:

- `source_surface_text`
- `target_surface_text`
- `source_lemmas`
- `target_lemmas`

To jest ważne dla downstream, żeby:

- hybrydyzator nie rekonstruował strony source z samych offsetów,
- notes/glossary mogły pracować bez dodatkowego odczytu snapshotów,
- debug alignmentu był czytelny bez lokalnego odtwarzania tekstu.

#### Paragraph alignment

- Jest teraz dwustopniowy, a nie pełnym brute-force na całym rozdziale.
- Etap 1:
  - retrieval kandydatów po embeddingach akapitów
  - ograniczenie do pozycyjnego bandu
  - domyślnie band jest już liczony automatycznie z geometrii rozdziału:
    `max(min_retrieval_position_band, abs(source_paragraph_count - target_paragraph_count))`
  - to znaczy, że anchor search nie porównuje akapitów daleko od przekątnej, jeśli nie ma jawnego override konfiguracyjnego
  - `top-k` kandydatów per source akapit
- Etap 2:
  - wykrywanie stabilnych anchorów `1:1`
  - cięcie rozdziału na lokalne pasma
  - monotoniczny lokalny DP tylko między anchorami
- Anchor detection jest już repeat-aware:
  - krótkie, powtarzalne akapity typu refren / slogan nie mogą być strong anchorami
  - fingerprint akapitu jest liczony po normalizacji `lowercase + strip punctuation + collapse spaces`
  - anchor score dostaje `repeat_penalty`
  - tie-break preferuje mniejszy `positional_error`, większą lokalną stabilność i lepszy `retrieval_rank`
- Powtarzalne akapity nadal mogą być finalnie alignowane przez local DP wewnątrz pasma.
- Ma pełne pokrycie rozdziału.
- Dopuszcza grupowania:
  - `(1,1)`
  - `(1,2)`
  - `(2,1)`
  - `(2,2)`
- `score_components` na poziomie paragraph zawierają już nie tylko embedding/length/lexical, ale też:
  - `sentence_count_ratio`
  - `position_prior`
  - `named_entity_overlap`
  - `rare_lemma_overlap`
  - `anchor_selected`
  - `anchor_score`
  - `retrieval_rank`
  - `repeat_count_source`
  - `repeat_count_target`
  - `repeat_penalty`
  - `positional_error`
  - `local_anchor_stability`
- `AlignmentCandidate.diagnostic_metadata` przechowuje też tekstowe przyczyny diagnostyczne, np.:
  - `anchor_selected_reason`
  - `anchor_rejected_reason`

#### Sentence alignment

- Jest monotoniczny wewnątrz dopasowanej pary akapitów.
- Ma pełne pokrycie dopasowanego bloku akapitowego.
- Dopuszcza te same luźniejsze grupowania co paragraph alignment:
  - `(1,1)`
  - `(1,2)`
  - `(2,1)`
  - `(2,2)`
- Jeśli paragraph alignment dostał `lexical_scorer` z `language_pair_profile`, ten sam scorer jest teraz jawnie propagowany do poziomów `sentence` i `span`, żeby niższe poziomy nie pracowały na zubożonym score.

#### Span alignment

- Jest uruchamiany tylko wtedy, gdy sentence candidate przechodzi warunek zejścia niżej.
- Kandydaci spanowi są budowani z analizy składniowej.
- Działa już nie tylko dla atomowych par `1:1`, ale też dla lokalnych bloków `1:n` i `n:1`.
- W takich przypadkach system buduje wspólny blok zdań i porównuje wszystkie sensowne `subtree/span` z obu stron bloku.
- To nie są już wyłącznie czyste subtree do liści.
- Dopuszczane są też większe, składniowo spójne spany typu:
  - `wojak pije`
  - `pije piwo`
  - `Stary wojak pije`
  - `Stary wojak pije piwo`
- Pełne zdanie nie jest traktowane jako `span`.
- Odrzucane są przypadki typu `sentence-minus-punctuation`.
- Nie należy wracać do agresywnego filtra, który odcinał sensowne duże spany `4/5` tokenów.

#### Token alignment

- Jest wykonywany wewnątrz już dopasowanego `span`.
- Dla `1:n` / `n:1` działa już na tokenach z całego lokalnego bloku zdań, nie tylko z pojedynczego zdania.
- Jest głównie leksykalny.
- Korzysta ze słownika lemma↔lemma, podobieństwa formy i embeddingów.
- Uwzględnia też zgodność polaryzacji negacji.
- Poprawne słownikowe match-e nie są już sztucznie spłaszczane do `1.0`.
- Score tokenowy ma teraz zachowywać informację o jakości dopasowania.
- `span -> token` nie schodzi już dla całego repertuaru spanów.
- Zejście jest greedy: najpierw najlepsze spany, a już zaaliginowane tokeny są blokowane dla słabszych, nakładających się spanów.

Przykładowa oczekiwana kolejność dla:

- `Stary -> Starý`
- `wojak -> voják`
- `pije -> pije`
- `piwo -> pivo`
- `dzisiaj -> dnes`

powinna być taka:

- `pije -> pije`
- `Stary -> Starý`
- `piwo -> pivo`
- `wojak -> voják`
- `dzisiaj -> dnes`

Ważne:

- `dzisiaj -> dnes` dostaje pełny `dictionary_match_score = 1.0`.
- Końcowy score tokenowy nie ma już ukrywać różnic między tymi parami.
- Konflikt polaryzacji ma obniżać score, a zgodność negacji ma go podnosić.
- Dla `pl-cs` trzeba utrzymywać dwie drogi wykrywania negacji:
  - cechy morfologiczne z `Stanza`
  - fallback powierzchniowy dla `pl` typu `nie + VERB`
- Ważne rozróżnienie:
  - bare token `podpalił -> nezapálil` ma być karany jako konflikt polaryzacji
  - bonus negacji należy się dopiero spanom po stronie source, które rzeczywiście zawierają `nie`

### Hybrydyzacja

Został wdrożony pierwszy kontrakt i minimalny runner `hybridization_plan`.

- nowy model Pydantic:
  - `src/hybrydyzer/models/hybridization.py`
- nowy runner:
  - `src/hybrydyzer/hybridization/runner.py`
- nowy loader configu:
  - `src/hybrydyzer/config/loader.py`
- nowy skrypt wykonawczy:
  - `scripts/run_hybridization.py`
- domyślny config eksperymentu:
  - `config/hybridization_config.yaml`
- runner przyjmuje jako wejście `AlignmentRunArtifact`
- runner utrzymuje oś odniesienia po stronie `source`
- runner wyprowadza `G(x)` analitycznie z pierwotnej funkcji chwilowej `g(x)`
- wspierane rodziny `g(x)`:
  - `linear`
  - `power`
  - `sigmoid`
  - `piecewise_linear`
- polityka budżetowa jest już konfigurowalna przez YAML:
  - `mode = weighted_sum` albo `lexicographic`
  - jawna lista `score_components`
  - jawne `tie_breakers`
- runner zapisuje:
  - `curve_trace`
  - `unit_decisions`
  - `selected_candidates`
  - puste, ale jawne:
    - `intro_annotations`
    - `lemma_index`

Zakres pierwszego etapu jest celowo wąski:

- jednostką wykonawczą pozostaje `paragraph` po stronie `source`
- dla danego paragrafu runner bierze już pod uwagę pełną pulę kandydatów z jego lokalnego drzewa:
  - `paragraph`
  - `sentence`
  - `span`
  - `token`
- kandydaci potomni są rzutowani na oś paragrafu źródłowego przez akumulację offsetów `source_span`
- pokrycie `CoveredSource` liczy jako pokrycie pozycji po stronie `source`, nie długość tekstu wynikowego
- `free` i `budget` są już rozdzielone wykonawczo
- `budget` działa iteracyjnie wewnątrz jednostki i po każdym kroku przelicza stan względem `G(x)`
- kandydat `budget` jest przyjmowany tylko wtedy, gdy zmniejsza bieżący `error(x)`
- stan `FamiliarTargetLemmas` jest aktualizowany po każdym przyjętym kandydacie

Aktualne ograniczenia pierwszego etapu:

- `free` działa obecnie w wersji stricte `all target lemmas familiar`, bez jeszcze pełnej polityki `familiarity_ratio`
- unia gratisów jest już deterministyczna, ale przypadki częściowych overlapów są na razie tylko rozstrzygane wykonawczo, bez osobnej diagnostyki planu
- `intro_annotations` i `lemma_index` nie są jeszcze materializowane z wybranych kandydatów
- skrypt wykonawczy ładuje już YAML config, ale model configu jest jeszcze celowo wąski względem pełnej specyfikacji i nie obejmuje jeszcze np. `familiarity_ratio` ani `future_target_exposure`

To jest jednak już realny punkt wejścia do kolejnego etapu:

- można uruchamiać planowanie hybrydyzacji na gotowym artifactcie alignmentu
- można testować zachowanie `H(x)` względem `G(x)` na osi `source`
- można dalej rozszerzać runner o zejście do kandydatów spanowych i tokenowych bez zmiany nazewnictwa core

### Wynik pełnego runu hybrydyzacji

Wykonano pełny run na:

- input:
  - `/tmp/hybrydyzer_full_book_alignment/full_book_alignment.json`
- config:
  - `config/hybridization_config.yaml`
- output:
  - `/tmp/hybrydyzer_hybridization_run/hybridization_plan.json`

Podstawowe statystyki wygenerowanego planu:

- `unit_decisions = 5167`
- `selected_candidates = 11792`
- `free_candidate_count = 9858`
- `budget_candidate_count = 1934`
- rozmiar planu:
  - `103236836` bajtów
- końcowy punkt krzywej:
  - `x = 1.0`
  - `g_local = 1.0`
  - `G_target = 0.38750000000000007`
  - `H_actual = 0.3875562269596293`
  - `error = 5.62269596292575e-05`

Ważna korekta semantyczna:

- `g(x)` to chwilowa targetyzacja
- `G(x)` to skumulowana targetyzacja, liczona jako całka z `g(x)`
- `G(x)` nie jest już sztucznie normalizowane do `1.0`
- dla tej konkretnej krzywej z `config/hybridization_config.yaml`:
  - `g(1) = 1.0`
  - `G(1) = 0.3875`

To oznacza, że aktualny run jest już zgodny z właściwą interpretacją specyfikacji: system dopasowuje `H(x)` do rzeczywistej całki `G(x)`, a nie do sztucznie przeskalowanej wersji.

## Najważniejsze decyzje merytoryczne

1. Oś odniesienia pozostaje po stronie source.
2. Nie przywracamy żadnego modelu danych specyficznego dla PL/CZ do core.
3. `lexical_coverage` jest liczone tylko dla lematów faktycznie obecnych w słowniku.
4. Brak wpisu słownikowego nie obniża coverage.
5. Miękkie podobieństwo formy jest osobnym sygnałem, a nie zamiennikiem słownika.
6. `soft_cognate` nie dopisuje nic do słownika; jest tylko fallbackiem kontrolowanym przez podobieństwo formy i semantyki.
7. Dla idiomów nie wymuszamy sztucznego alignmentu słowo-w-słowo, jeśli lepiej działa większy `span`.
8. Na etapie `span` nie odcinamy jeszcze agresywnie kandydatów tylko dlatego, że nie są top-1; to późniejszy problem hybrydyzatora.
9. Polaryzacja negacji należy do sygnałów alignmentu; `nie podpalił -> nezapálil` powinno być preferowane nad `podpalił -> nezapálil`, ale ten bonus ma działać na poziomie spanów, nie przez sztuczne oznaczanie gołego polskiego czasownika jako zanegowanego tokenu.

## Co zostało sprawdzone ręcznie

### Proste zdanie referencyjne

Dla:

- source: `Stary wojak pije piwo dzisiaj.`
- target: `Starý voják pije pivo dnes.`

system daje sensowne:

- `sentence`
- `span`
- `token`

oraz poprawną kolejność confidence na poziomie tokenów.

### Trudniejszy przykład idiomatyczny z Szwejka

W korpusie zostało sprawdzone:

- PL: `Ładnej kaszy nam nawarzyli w tym Serajewie.`
- CS: `Ty nám to pěkně v tom Sarajevu vyvedli.`

Aktualny wynik jest dobry jakościowo:

- system dobrze wydziela i alignuje łatwy, ważny fragment lokalizacyjny:
  - `w tym Serajewie -> v tom Sarajevu`
  - `tym Serajewie -> tom Sarajevu`
- pozostała część zdania jest bardziej idiomatyczna i pozostaje trudniejsza tokenowo

To nie jest obecnie traktowane jako błąd wymagający natychmiastowej zmiany heurystyk.

## Gdzie szukać kodu

### Ingest / preprocess / profile

- `src/hybrydyzer/models/ingest.py`
- `src/hybrydyzer/ingest/`
- `src/hybrydyzer/pipeline/ingest_pipeline.py`
- `src/hybrydyzer/pipeline/parallel_ingest_pipeline.py`
- `src/hybrydyzer/profiles/books/szwejk.yaml`
- `src/hybrydyzer/profiles/language_pairs/pl-cs.yaml`

### Słownik i analiza tekstu

- `src/hybrydyzer/dictionary/`
- `src/hybrydyzer/language_pairs/runtime.py`
- `src/hybrydyzer/text_analysis.py`
- `src/hybrydyzer/lemmatization.py`

### Alignment

- `src/hybrydyzer/models/alignment.py`
- `src/hybrydyzer/alignment/paragraph_aligner.py`
- `src/hybrydyzer/alignment/sentence_aligner.py`
- `src/hybrydyzer/alignment/span_aligner.py`
- `src/hybrydyzer/alignment/token_aligner.py`
- `src/hybrydyzer/alignment/dependency_span_candidates.py`
- `src/hybrydyzer/alignment/span_descent.py`
- `src/hybrydyzer/pipeline/paragraph_alignment_pipeline.py`

### Hybrydyzacja

- `src/hybrydyzer/models/hybridization.py`
- `src/hybrydyzer/hybridization/runner.py`
- `src/hybrydyzer/config/loader.py`
- `scripts/run_hybridization.py`
- `config/hybridization_config.yaml`
- `schemas/hybridization_plan.schema.json`
- `examples/minimal_hybridization_plan.json`
- `tests/unit/test_hybridization_runner.py`

## Wydajność i runner

Pełny run alignmentu jest już domknięty, ale warto zachować wiedzę wykonawczą:

- runner:
  - `scripts/run_paragraph_alignment_pipeline.py`
- zapisuje:
  - checkpointy per rozdział
  - `alignment_progress.json`
  - `lower_alignment_progress.json`
  - opcjonalny sidecar profilujący
- przy resume stabilniej działał z:
  - żywym terminalem
  - `stdbuf -oL -eL`
  - i jednoczesnym `tee` do pliku debugowego

Najważniejsze obserwacje wydajnościowe:

- realny bottleneck siedzi głównie w głębokim zejściu `sentence -> span -> token`, a nie w samym paragraph retrieval
- `ThreadPoolExecutor` na niższych poziomach nadal nie wykorzystuje dobrze wielordzeniowego CPU
- proces w praktyce często zachowuje się prawie jednowątkowo
- potrzebne były poprawki cache/batchingu:
  - cache pełnej analizy `Stanza` po `(lang, text)`
  - cache lematów per `(lang, text)`
  - prewarm analysis chapter-level
  - prewarm token-surface embeddings
  - naprawa `prepare_texts()` dla backendu `e5`, tak żeby rzeczywiście grzało cache pod prefiksami `query:` / `passage:`

To poprawiło stabilność i ograniczyło część zbędnej pracy, ale nie zamknęło jeszcze tematu optymalizacji wielordzeniowej. Jeśli kiedyś będzie potrzebny kolejny pełny rerun alignmentu, najbardziej obiecujący kierunek dalszej optymalizacji to process-based parallelism niższych poziomów, a nie kolejne lekkie poprawki threadów.

## Rekomendowany następny krok

Następny agent powinien kontynuować hybrydyzację, już na bazie wdrożonego pierwszego kontraktu:

1. potraktować `full_book_alignment.json` jako wejściowy artifact alignmentu
2. oprzeć selekcję `free` na właściwym `familiarity_ratio`, a nie tylko na trybie `all familiar`
3. stroić krzywą `g(x)` i ranking budżetowy już na właściwej semantyce `G(x) = ∫ g`
4. dodać jawne diagnostyki overlapów i deterministycznej unii gratisów do planu
5. zacząć materializować `intro_annotations` i `lemma_index` z wybranych kandydatów
6. rozszerzyć model configu o brakujące elementy specyfikacji, np. `familiarity_ratio` i `future_target_exposure`
7. nie wracać już do domykania alignmentu, chyba że wyjdzie konkretny błąd jakościowy w downstream

## Krótkie ostrzeżenia dla kolejnego agenta

- Nie przywracać PL/CZ-specyficznych nazw do core.
- Nie zmieniać `lexical_coverage` na surface-overlap.
- Nie robić z token alignera klasyfikatora zero-jedynkowego.
- Nie ciąć agresywnie kandydatów spanowych na zbyt wczesnym etapie.
- Nie usuwać dużych sensownych spanów typu `Stary wojak pije piwo`; odrzucane mają być głównie przypadki typu `pełne zdanie bez końcowej interpunkcji`.
