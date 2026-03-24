# Szwejk Parallel Corpus

## Obserwacje z obecnych snapshotów

`corpus/pl_szwejk.json`

- `chapter_count = 33`

`corpus/cs_szwejk.json`

- `chapter_count = 29`

## Znaczenie dla architektury

To nie jest anomalia techniczna, tylko realna własność źródeł.

System musi wspierać:

- różny całkowity zakres tekstów,
- wspólny zakres równoległy krótszy niż pełny `source_text`,
- ręczne lub półautomatyczne określenie cut-off w `book_profile`.

## Decyzja robocza dla pierwszego deploymentu

Dla "Szwejka":

- ingest parsuje pełne EPUB-y,
- preprocess buduje pełne snapshoty obu wersji,
- `book_profile/szwejk` definiuje zakres wspólny do alignmentu i hybrydyzacji,
- nadmiarowy ogon polskiego tekstu pozostaje poza zakresem pierwszego deploymentu, chyba że później zostanie jawnie obsłużony.
