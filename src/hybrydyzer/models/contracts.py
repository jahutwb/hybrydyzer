"""Implementation placeholders for contract models.

Start from ingest/preprocess contracts, then move downstream:
source manifests, parsed corpus snapshots, alignment artifacts,
hybridization plans, notes/glossary plans, and reports.
"""

from .common import StrictModel


class PlaceholderContract(StrictModel):
    """Temporary placeholder to keep the package importable."""

    name: str = "replace-me"
