.PHONY: lint typecheck test export-schemas

lint:
	ruff check src tests

typecheck:
	mypy src

test:
	pytest

export-schemas:
	PYTHONPATH=src python scripts/export_schemas.py
