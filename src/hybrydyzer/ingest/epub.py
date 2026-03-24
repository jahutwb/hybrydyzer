"""EPUB ingest helpers for source manifests and parsed corpus snapshots."""

from __future__ import annotations

import hashlib
import posixpath
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from hybrydyzer.models.ingest import (
    Chapter,
    EpubSourceProvenance,
    IngestMetadata,
    Paragraph,
    ParallelTextScope,
    ParsedCorpusSnapshot,
    Sentence,
    SourceFile,
    SourceFragment,
    SourceManifest,
)

EPUB_MEDIA_TYPE = "application/epub+zip"
EPUB_CONTAINER_PATH = "META-INF/container.xml"
EPUB_PARSER_NAME = "epub_ingest"
EPUB_PARSER_VERSION = "0.1.0"

_CONTAINER_NS = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}
_OPF_NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
_XHTML_NS = {"xhtml": "http://www.w3.org/1999/xhtml"}


@dataclass(frozen=True)
class _EpubPackage:
    title: str
    unique_identifier: str | None
    package_document_path: str
    navigation_document_path: str | None
    spine_paths: list[str]


def build_source_manifest_from_epub(
    epub_path: Path,
    source_lang: str,
    manifest_id: str,
    ingest_config_version: int,
) -> SourceManifest:
    """Build a source manifest for a primary EPUB input."""

    package = _read_epub_package(epub_path)
    checksum_sha256 = hashlib.sha256(epub_path.read_bytes()).hexdigest()
    source_file = SourceFile(
        file_id=f"{source_lang}_primary_epub",
        path=str(epub_path),
        media_type=EPUB_MEDIA_TYPE,
        source_lang=source_lang,
        role="primary",
        checksum_sha256=checksum_sha256,
        byte_size=epub_path.stat().st_size,
        provenance=EpubSourceProvenance(
            container_path=EPUB_CONTAINER_PATH,
            package_document_path=package.package_document_path,
            navigation_document_path=package.navigation_document_path,
            unique_identifier=package.unique_identifier,
        ),
    )
    return SourceManifest(
        manifest_id=manifest_id,
        source_lang=source_lang,
        title=package.title,
        source_files=[source_file],
        ingest_config_version=ingest_config_version,
    )


def parse_epub_to_snapshot(manifest: SourceManifest) -> ParsedCorpusSnapshot:
    """Parse a primary EPUB source into a validated corpus snapshot."""

    primary_source = _select_primary_epub_source(manifest)
    epub_path = Path(primary_source.path)
    package = _read_epub_package(epub_path)

    chapters = _parse_chapters(epub_path, manifest.source_lang, manifest.title, package)
    return ParsedCorpusSnapshot(
        snapshot_id=f"{manifest.manifest_id}_snapshot",
        source_lang=manifest.source_lang,
        title=manifest.title,
        metadata=IngestMetadata(
            manifest_id=manifest.manifest_id,
            source_file_ids=[item.file_id for item in manifest.source_files],
            parser=EPUB_PARSER_NAME,
            parser_version=EPUB_PARSER_VERSION,
            primary_source_provenance=primary_source.provenance,
            parallel_text_scope=ParallelTextScope(scope_status="unknown"),
        ),
        chapters=chapters,
    )


def _select_primary_epub_source(manifest: SourceManifest) -> SourceFile:
    candidates = [
        item
        for item in manifest.source_files
        if item.role == "primary" and item.media_type == EPUB_MEDIA_TYPE
    ]
    if len(candidates) != 1:
        msg = f"Expected exactly one primary EPUB source in manifest {manifest.manifest_id}"
        raise ValueError(msg)
    return candidates[0]


def _read_epub_package(epub_path: Path) -> _EpubPackage:
    with ZipFile(epub_path) as archive:
        container_root = ET.fromstring(archive.read(EPUB_CONTAINER_PATH))
        rootfile = container_root.find("c:rootfiles/c:rootfile", _CONTAINER_NS)
        if rootfile is None:
            msg = f"EPUB {epub_path} does not define a package document"
            raise ValueError(msg)
        package_document_path = rootfile.attrib["full-path"]

        package_root = ET.fromstring(archive.read(package_document_path))
        package_dir = posixpath.dirname(package_document_path)

        title = _first_text(package_root.findall("opf:metadata/dc:title", _OPF_NS))
        if title is None:
            msg = f"EPUB {epub_path} does not define dc:title"
            raise ValueError(msg)

        identifier = _resolve_unique_identifier(package_root)
        manifest_items: dict[str, tuple[str, str | None]] = {}
        navigation_document_path: str | None = None
        for item in package_root.findall("opf:manifest/opf:item", _OPF_NS):
            href = item.attrib.get("href")
            item_id = item.attrib.get("id")
            if href is None or item_id is None:
                continue
            resolved_path = posixpath.normpath(posixpath.join(package_dir, href))
            manifest_items[item_id] = (resolved_path, item.attrib.get("properties"))
            if "nav" in (item.attrib.get("properties") or "").split():
                navigation_document_path = resolved_path

        spine_paths: list[str] = []
        for itemref in package_root.findall("opf:spine/opf:itemref", _OPF_NS):
            idref = itemref.attrib.get("idref")
            if idref is None:
                continue
            href = manifest_items.get(idref)
            if href is not None:
                spine_paths.append(href[0])

    return _EpubPackage(
        title=_normalize_whitespace(title),
        unique_identifier=identifier,
        package_document_path=package_document_path,
        navigation_document_path=navigation_document_path,
        spine_paths=spine_paths,
    )


def _parse_chapters(
    epub_path: Path,
    source_lang: str,
    book_title: str,
    package: _EpubPackage,
) -> list[Chapter]:
    book_slug = _slugify(book_title) or "book"
    chapters: list[Chapter] = []
    included_chapter_index = 0
    with ZipFile(epub_path) as archive:
        for source_path in package.spine_paths:
            if _should_skip_spine_document(source_path):
                continue
            root = ET.fromstring(archive.read(source_path))
            title = _extract_chapter_title(root, len(chapters) + 1)
            if not chapters and _normalize_whitespace(title) == _normalize_whitespace(book_title):
                continue
            paragraphs = _extract_paragraphs(
                root=root,
                chapter_prefix=f"book-{source_lang}-{book_slug}-ch-{included_chapter_index + 1:03d}",
                source_path=source_path,
            )
            if not paragraphs:
                continue
            included_chapter_index += 1
            chapter_id = f"book-{source_lang}-{book_slug}-ch-{included_chapter_index:03d}"
            chapters.append(
                Chapter(
                    id=chapter_id,
                    index=included_chapter_index,
                    title=title,
                    label=title,
                    source_path=source_path,
                    paragraphs=paragraphs,
                )
            )
    if not chapters:
        msg = f"EPUB {epub_path} did not yield any textual chapters"
        raise ValueError(msg)
    return chapters


def _should_skip_spine_document(source_path: str) -> bool:
    stem = Path(source_path).stem.lower()
    return stem in {"about", "title", "toc", "nav"}


def _extract_chapter_title(root: ET.Element, chapter_index: int) -> str:
    for xpath in (
        ".//xhtml:body/xhtml:h1",
        ".//xhtml:body/xhtml:h2",
        ".//xhtml:head/xhtml:title",
    ):
        node = root.find(xpath, _XHTML_NS)
        if node is not None:
            text = _normalize_whitespace("".join(node.itertext()))
            if text:
                return text
    return f"Chapter {chapter_index}"


def _extract_paragraphs(root: ET.Element, chapter_prefix: str, source_path: str) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []
    chapter_char_offset = 0
    paragraph_index = 0
    for element in root.findall(".//xhtml:body//xhtml:p", _XHTML_NS):
        for text in _extract_logical_paragraph_texts(element):
            paragraph_index += 1
            paragraph_id = f"{chapter_prefix}-p-{paragraph_index:04d}"
            paragraphs.append(
                Paragraph(
                    id=paragraph_id,
                    index=paragraph_index,
                    text=text,
                    char_start=chapter_char_offset,
                    char_end=chapter_char_offset + len(text),
                    sentences=_split_sentences(paragraph_id, text),
                    source_fragments=[
                        SourceFragment(
                            source_path=source_path,
                            element_tag="p",
                            ordinal=paragraph_index - 1,
                            text_offset_start=0,
                            text_offset_end=len(text),
                        )
                    ],
                )
            )
            chapter_char_offset += len(text) + 1
    return paragraphs


def _extract_logical_paragraph_texts(element: ET.Element) -> list[str]:
    serialized = ET.tostring(element, encoding="unicode")
    inner_xml = re.sub(r"^<[^>]+>|</[^>]+>$", "", serialized)
    raw_chunks = re.split(r"<[^>]*br\s*/?>", inner_xml)

    paragraphs: list[str] = []
    for chunk in raw_chunks:
        text = re.sub(r"<[^>]+>", "", chunk)
        normalized = _normalize_whitespace(text)
        if normalized:
            paragraphs.append(normalized)
    return paragraphs


def _split_sentences(paragraph_id: str, text: str) -> list[Sentence]:
    sentence_pattern = re.compile(r".+?(?:[.!?]+(?=\s+|$)|$)")
    sentences: list[Sentence] = []
    search_from = 0
    for sentence_index, match in enumerate(sentence_pattern.finditer(text), start=1):
        sentence_text = match.group(0).strip()
        if not sentence_text:
            continue
        char_start = text.index(sentence_text, search_from)
        char_end = char_start + len(sentence_text)
        search_from = char_end
        sentences.append(
            Sentence(
                id=f"{paragraph_id}-s-{sentence_index:04d}",
                index=sentence_index,
                text=sentence_text,
                char_start=char_start,
                char_end=char_end,
            )
        )
    if sentences:
        return sentences
    return [
        Sentence(
            id=f"{paragraph_id}-s-0001",
            index=1,
            text=text,
            char_start=0,
            char_end=len(text),
        )
    ]


def _resolve_unique_identifier(package_root: ET.Element) -> str | None:
    unique_identifier_id = package_root.attrib.get("unique-identifier")
    if unique_identifier_id:
        for node in package_root.findall("opf:metadata/dc:identifier", _OPF_NS):
            if node.attrib.get("id") == unique_identifier_id:
                text = _normalize_whitespace("".join(node.itertext()))
                if text:
                    return text
    identifier = _first_text(package_root.findall("opf:metadata/dc:identifier", _OPF_NS))
    return _normalize_whitespace(identifier) if identifier else None


def _first_text(nodes: list[ET.Element]) -> str | None:
    for node in nodes:
        text = "".join(node.itertext())
        if text and text.strip():
            return text
    return None


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    collapsed = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_value.lower())
    return collapsed.strip("-")
