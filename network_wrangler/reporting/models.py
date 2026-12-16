"""Data structures for representing before/after network diffs."""

from __future__ import annotations

from enum import Enum

import geopandas as gpd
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
