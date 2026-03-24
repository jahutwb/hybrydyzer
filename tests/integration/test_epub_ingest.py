from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from hybrydyzer.ingest.epub import build_source_manifest_from_epub, parse_epub_to_snapshot
from hybrydyzer.models.ingest import ParsedCorpusSnapshot


def _write_fixture_epub(path: Path) -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        archive.writestr(
            "META-INF/container.xml",
            """<?xml version="1.0" encoding="utf-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
""",
            compress_type=ZIP_DEFLATED,
        )
        archive.writestr(
            "OEBPS/content.opf",
            """<?xml version="1.0" encoding="utf-8"?>
<package version="3.0" unique-identifier="bookid" xmlns="http://www.idpf.org/2007/opf">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">fixture-book-id</dc:identifier>
    <dc:title>Fixture Szwejk Excerpt</dc:title>
    <dc:language>pl</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ch1" href="Text/chapter1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="Text/chapter2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
</package>
""",
            compress_type=ZIP_DEFLATED,
        )
        archive.writestr(
            "OEBPS/nav.xhtml",
            """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Navigation</title></head>
  <body><nav><ol><li>Ignored</li></ol></nav></body>
</html>
""",
            compress_type=ZIP_DEFLATED,
        )
        archive.writestr(
            "OEBPS/Text/chapter1.xhtml",
            """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Wstęp</title></head>
  <body>
    <h1>Wstęp</h1>
    <p>Wielkie czasy wymagają wielkich ludzi. Szwejk idzie dalej.</p>
    <p>Drugi akapit bez niespodzianek.</p>
  </body>
</html>
""",
            compress_type=ZIP_DEFLATED,
        )
        archive.writestr(
            "OEBPS/Text/chapter2.xhtml",
            """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Rozdział 1</title></head>
  <body>
    <h1>Rozdział 1</h1>
    <p>Pierwsze zdanie rozdziału drugiego.</p>
  </body>
</html>
""",
            compress_type=ZIP_DEFLATED,
        )


def test_parse_epub_to_snapshot_builds_valid_contract(tmp_path: Path) -> None:
    epub_path = tmp_path / "fixture_szwejk.epub"
    _write_fixture_epub(epub_path)

    manifest = build_source_manifest_from_epub(
        epub_path=epub_path,
        source_lang="pl",
        manifest_id="manifest_fixture_pl",
        ingest_config_version=1,
    )

    snapshot = parse_epub_to_snapshot(manifest)
    validated = ParsedCorpusSnapshot.model_validate(snapshot.model_dump())

    assert manifest.source_files[0].media_type == "application/epub+zip"
    assert manifest.source_files[0].provenance is not None
    assert manifest.source_files[0].provenance.package_document_path == "OEBPS/content.opf"
    assert snapshot.title == "Fixture Szwejk Excerpt"
    assert snapshot.metadata.parallel_text_scope.scope_status == "unknown"
    assert len(snapshot.chapters) == 2
    assert snapshot.chapters[0].source_path == "OEBPS/Text/chapter1.xhtml"
    assert snapshot.chapters[0].paragraphs[0].source_fragments[0].source_path == "OEBPS/Text/chapter1.xhtml"
    assert snapshot.chapters[0].paragraphs[0].sentences[0].text == "Wielkie czasy wymagają wielkich ludzi."
    assert snapshot.chapters[0].paragraphs[0].sentences[1].char_start > 0
    assert validated.metadata.primary_source_provenance is not None
