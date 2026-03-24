# Corpus Snapshots

Ten katalog zawiera snapshoty po etapie ingest/preprocess.

Aktualnie:

- `pl_szwejk.json`
- `cs_szwejk.json`

Zastosowanie:

- fixture'y i debug downstream,
- referencja dla kontraktu parsowania EPUB,
- szybkie uruchamianie pipeline'u bez ponownego ingestu.

Ograniczenie:

- snapshoty pochodzą ze starego projektu i powinny być traktowane jako dane pomocnicze oraz materiał referencyjny,
- źródłem pierwotnym nadal pozostają EPUB-y w `raw_texts/`.
