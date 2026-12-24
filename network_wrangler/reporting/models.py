"""Data structures for representing before/after network diffs."""

from __future__ import annotations

from enum import Enum

import geopandas as gpd
import pandas as pd
from pydantic import BaseModel, ConfigDict


class ChangeType(Enum):
    """Classification of how a single record changed between a before/after network snapshot."""

    ADDED = "added"
    DELETED = "deleted"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"


class RoadwayDiff(BaseModel):
    """Before/after diff of a roadway network.

    Attributes:
        links: links_df outer-joined on `model_link_id`, with `change_type` and
            `changed_fields` columns added.
        nodes: nodes_df outer-joined on `model_node_id`, with `change_type` and
            `changed_fields` columns added.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    links: gpd.GeoDataFrame
    nodes: gpd.GeoDataFrame


class TransitDiff(BaseModel):
    """Before/after diff of a transit network.

    Each attribute is the matching `feed` table outer-joined on its key, with `change_type` and
    `changed_fields` columns added. Entries of `changed_fields` are prefixed by table name (e.g.
    `frequencies.headway_secs`); see `diff_transit()`.

    Attributes:
        trips: Also reports changes to the trip's frequencies, stop_times and shapes. Has an
            extra boolean `rerouted` column: True when the same `trip_id` follows a different
            `shape_model_node_id` sequence.
        frequencies: Keyed on (`trip_id`, `start_time`).
        stop_times: Keyed on (`trip_id`, `stop_sequence`).
        shapes: Keyed on (`shape_id`, `shape_pt_sequence`).
        stops: Keyed on `stop_id`.
        routes: Keyed on `route_id`.
        agencies: Keyed on `agency_id`; None when the feed has no agencies table.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    trips: pd.DataFrame
    frequencies: pd.DataFrame
    stop_times: pd.DataFrame
    shapes: pd.DataFrame
    stops: pd.DataFrame
    routes: pd.DataFrame
    agencies: pd.DataFrame | None = None
