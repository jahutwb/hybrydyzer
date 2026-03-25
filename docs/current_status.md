# Current Status

Ten dokument jest roboczym handoffem implementacyjnym dla kolejnych agentów pracujących w repo `hybrydyzer`.

Stan opisuje repo po wdrożeniu fundamentów ingest/preprocess/alignment dla pierwszego deploymentu:

- `language_pair_profile = pl-cs`
- `book_profile = szwejk`

Core ma nadal pozostać ogólny dla `source_lang -> target_lang`.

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

## Co jeszcze blokuje pełny alignment całego tekstu

### 1. Stabilny full-run runner

Potrzebny jest jeden pewny runner, który:

- przetwarza wszystkie 29 wspólnych rozdziałów
- zapisuje `AlignmentRunArtifact`
- ma checkpointy per rozdział
- nie wymaga ręcznego składania wyników z debug-runów

### 2. Koszt pełnego przebiegu

Logika działa, ale pełny przebieg jest kosztowny przez:

- `Stanza`
- embeddingi
- gęste scorowanie spanów

Przed pełnym runem warto dopiąć:

- checkpointy per rozdział
- ewentualny cache embeddingów per kandydat/rozdział
- ostrożne ograniczenie eksplozji kandydatów spanowych, ale bez psucia jakości

Do repo został dołożony sidecar profilujący alignment:

- `src/hybrydyzer/models/alignment_profiling.py`
- `src/hybrydyzer/alignment/profiling.py`
- `scripts/run_paragraph_alignment_pipeline.py --profiling-json ...`

Sidecar liczy osobno:

- `paragraph_alignment_seconds`
- `sentence_alignment_seconds`
- `span_alignment_seconds`
- `token_alignment_seconds`
- liczbę kandydatów i par scorowanych na poziomach `sentence / span / token`

Ma to służyć do estymacji pełnego runu po przetworzeniu krótkiego wycinka, bez mieszania tych danych do głównego alignment artifactu.

Dodatkowo pipeline paragraph alignmentu ma teraz `lower_alignment_workers`, a CLI:

- `scripts/run_paragraph_alignment_pipeline.py --lower-alignment-workers N`

To równolegli poziomy `sentence/span/token` per paragraph candidate po zakończeniu paragraph alignmentu. Nie zmienia semantyki alignmentu; ma tylko lepiej wykorzystać wielordzeniowy CPU przy jednej współdzielonej karcie GPU.

Ważna obserwacja wykonawcza z realnego full runu:

- obecny bottleneck nie siedzi głównie w `token`
- `ThreadPoolExecutor` na niższych poziomach nie daje jeszcze dobrego wykorzystania wielu rdzeni
- w praktyce proces potrafi wyglądać prawie jednowątkowo, jeśli akurat dominuje paragraph-level lub Pythonowe pętle scorujące

Żeby ograniczyć zbędną pracę, zostały już dodane pierwsze poprawki cache/batchingu:

- `StanzaAnalysisBackend.prepare_texts(lang, texts)` potrafi pregrzać analizę dla wielu tekstów i wkłada wynik do cache po `(lang, text)`
- `StanzaLemmatizerBackend.prepare_texts(...)` przekazuje ten prewarm dalej
- `LexicalCoverageScorer` ma teraz własny cache lematów per `(lang, text)` i nie powinien lematyzować tego samego tekstu wielokrotnie
- alignery `paragraph` i `sentence` przy budowaniu `source_lemmas/target_lemmas` korzystają już z tego cache, a nie wołają lematyzacji za każdym razem od zera
- `token_aligner` batchowo prewarms embeddingi dla wszystkich token surfaces w danym spanie, zamiast liczyć pierwszy raz każdą powierzchnię w pętli `token x token`
- pipeline prewarms chapter-level zasoby językowe dla tekstów akapitów i zdań przed wejściem w właściwy alignment rozdziału

To nie rozwiązuje jeszcze całego problemu przepustowości, ale ogranicza dwa ewidentne źródła marnowania czasu:

- powtórne `Stanza` dla tych samych tekstów
- zbyt drobne, niebatchowane pierwsze wywołania embeddingów dla tokenów

Runner zapisuje też teraz postęp wewnątrz rozdziału do:

- `work_dir/lower_alignment_progress.json`

oraz nadpisuje częściowy checkpoint chaptera po każdym domkniętym `paragraph -> sentence/span/token` bloku. To ma zapobiegać sytuacji, w której długi rozdział znika bez żadnego śladu po abortcie albo awarii procesu.

### 3. Przegląd kilku trudniejszych przypadków

Przed pełnym runem dobrze jeszcze obejrzeć ręcznie:

- idiomy
- dialogi
- zdania rozbijane `1:2`
- zdania łączone `2:1`
- końcówkę wspólnego korpusu `29:393 -> 29:314`

## Rekomendowany następny krok

Następny agent powinien zrobić w tej kolejności:

1. dołożyć stabilny runner full-text alignmentu z checkpointami per rozdział
2. odpalić profilowanie na krótkim wycinku i policzyć realne tempo etapów
3. dopiero potem wygenerować pełny `AlignmentRunArtifact` dla wspólnego korpusu Szwejka
4. obejrzeć kilka rozdziałów ręcznie
5. dopiero potem decydować, czy trzeba ruszać heurystyki idiomów lub koszty pełnego runu

## Krótkie ostrzeżenia dla kolejnego agenta

- Nie przywracać PL/CZ-specyficznych nazw do core.
- Nie zmieniać `lexical_coverage` na surface-overlap.
- Nie robić z token alignera klasyfikatora zero-jedynkowego.
- Nie ciąć agresywnie kandydatów spanowych na zbyt wczesnym etapie.
- Nie usuwać dużych sensownych spanów typu `Stary wojak pije piwo`; odrzucane mają być głównie przypadki typu `pełne zdanie bez końcowej interpunkcji`.
