# First Implementation Task

## Cel

Pierwszy implementacyjny Codex powinien zacząć od etapu `ingest/preprocess`.

## Konkretne zadanie startowe

1. zamodelować pełne kontrakty Pydantic dla:
   - `source_manifest`
   - `parsed_corpus_snapshot`
2. rozszerzyć je tak, aby objęły:
   - provenance EPUB
   - identyfikację jednostek
   - metadane o zakresie wspólnym i nadmiarowym
3. napisać parser EPUB, który wygeneruje snapshot zgodny z kontraktem
4. dodać test integracyjny parsujący przynajmniej jeden mały fixture EPUB albo fixture HTML extracted from EPUB

## Czego nie robić na starcie

- nie zaczynać od renderera
- nie zaczynać od polityki hybrydyzacji
- nie rozszerzać core o reguły PL/CZ

## Definicja done dla tego tasku

- parser ingestu czyta EPUB
- zwraca `parsed_corpus_snapshot`
- snapshot przechodzi walidację Pydantic
- snapshot jest zgodny ze schematem JSON
- istnieje test obejmujący co najmniej jeden realny fragment wejścia
