"""Temporary controls for reproducing historical experimental protocols."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentalOptions:
    official_parts_only: bool = True
    require_semantic_match: bool = True
    include_background_centroid: bool = False
