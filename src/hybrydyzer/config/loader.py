"""Config loader placeholders."""

from pathlib import Path
from typing import Any

import yaml

from hybrydyzer.models.hybridization import HybridizationConfig


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file as a plain dictionary."""

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        msg = f"Expected mapping at top level in {path}"
        raise ValueError(msg)
    return data


def load_hybridization_config(path: Path) -> HybridizationConfig:
    """Load a hybridization YAML config into a validated runtime model."""

    payload = load_yaml(path)
    return HybridizationConfig.model_validate(payload)
