"""Repository-local path helpers."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
CONFIG_DIR = REPO_ROOT / "config"
SCHEMAS_DIR = REPO_ROOT / "schemas"
EXAMPLES_DIR = REPO_ROOT / "examples"
TEMPLATES_DIR = REPO_ROOT / "templates"
RAW_TEXTS_DIR = REPO_ROOT / "raw_texts"
CORPUS_DIR = REPO_ROOT / "corpus"
PROFILES_DIR = REPO_ROOT / "src" / "hybrydyzer" / "profiles"
