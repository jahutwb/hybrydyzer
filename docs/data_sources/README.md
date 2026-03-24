# Data Sources

## Surowe źródła

Repo zawiera surowe pliki wejściowe w `raw_texts/`.

Aktualny stan:

- `raw_texts/pl/Przygody_dobrego_wojaka_Szwejka.epub`
- `raw_texts/cs/Osudy_dobrého_vojáka_Švejka_za_světové_války.epub`

Pliki PDF w `raw_texts/cs/` mogą służyć wyłącznie pomocniczo do ręcznej weryfikacji i debugowania. Nie powinny być traktowane jako główne źródło pipeline'u.

## Snapshoty po parsowaniu

Repo zawiera też stare snapshoty korpusu:

- `corpus/pl_szwejk.json`
- `corpus/cs_szwejk.json`

Te pliki są przydatne jako:

- materiał referencyjny dla kontraktu etapu ingest/preprocess,
- fixture'y do dalszych etapów pipeline'u,
- szybki input do debugowania bez ponownego parsowania EPUB.

Nie są jednak źródłem pierwotnym. Źródłem pierwotnym pozostają EPUB-y.

## Znane ograniczenie materiału "Szwejk"

Aktualny snapshot wskazuje:

- polski korpus ma 33 rozdziały,
- czeski korpus ma 29 rozdziałów,
- tekst czeski kończy się w przybliżeniu w połowie polskiego rozdziału 29.

Wniosek implementacyjny:

- `book_profile/szwejk` musi jawnie opisać wspólny zakres materiału,
- alignment nie może zakładać pełnego 1:1 do końca polskiego tekstu,
- etap ingest/preprocess powinien umożliwiać oznaczanie zakresu wspólnego oraz części nadmiarowych po stronie jednego języka.

## Wymaganie dla nowego pipeline'u

Nowy pipeline powinien umieć:

1. sparsować EPUB,
2. zbudować zunifikowany snapshot korpusu,
3. oznaczyć metadane źródła i pochodzenia,
4. opisać różnice zakresu między wersjami równoległymi.
