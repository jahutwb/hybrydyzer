"""Shared model primitives used across the pipeline."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Shared strict base model for all contract objects."""

    model_config = ConfigDict(extra="forbid", frozen=False)

