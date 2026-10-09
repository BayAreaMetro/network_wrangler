"""Data structures for representing before/after network diffs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import geopandas as gpd
import pandas as pd


class ChangeType(Enum):
    """Classification of how a single record changed between a before/after network snapshot."""

    ADDED = "added"
    DELETED = "deleted"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"
    REROUTED = "rerouted"


@dataclass
class RoadwayDiff:
    """Before/after diff of a roadway network.

    Attributes:
        links: links_df outer-joined on `model_link_id`, with `change_type` and
            `changed_fields` columns added.
        nodes: nodes_df outer-joined on `model_node_id`, with `change_type` and
            `changed_fields` columns added.
    """

    links: gpd.GeoDataFrame
    nodes: gpd.GeoDataFrame


@dataclass
class TransitDiff:
    """Before/after diff of a transit network.

    Attributes:
        trips: feed.trips outer-joined on `trip_id`, with `change_type` and
            `changed_fields` columns added. Rerouted trips (same `trip_id`, different
            `shape_model_node_id` sequence) are labeled with `change_type == ChangeType.REROUTED`.
        frequencies: feed.frequencies outer-joined on (`trip_id`, `start_time`), with
            `change_type` and `changed_fields` columns added.
        geometries: before/after line geometries for added, deleted, and rerouted trips, keyed
            by a descriptive name (e.g. "after", "before_rerouted") for rendering.
    """

    trips: pd.DataFrame
    frequencies: pd.DataFrame
    geometries: dict[str, gpd.GeoDataFrame]
