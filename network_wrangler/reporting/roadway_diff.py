"""Diffing a roadway network's links and nodes between two snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._diff_table import _diff_table
from .models import RoadwayDiff

if TYPE_CHECKING:
    from ..roadway.network import RoadwayNetwork

# Wrangler-controlled metadata that shouldn't count as a project-caused change.
LINKS_EXCLUDE_COLS = ["model_link_id_idx", "projects", "ML_projects", "managed"]
LINKS_GEOMETRY_COLS = ["geometry", "ML_geometry"]

NODES_EXCLUDE_COLS = ["model_node_idx", "projects"]
NODES_GEOMETRY_COLS = ["geometry"]


def diff_roadway(before: RoadwayNetwork, after: RoadwayNetwork) -> RoadwayDiff:
    """Diffs a roadway network's links_df and nodes_df between a before/after snapshot.

    Args:
        before: RoadwayNetwork snapshot taken before the project was applied.
        after: RoadwayNetwork snapshot taken after the project was applied.

    Returns:
        RoadwayDiff with `links` and `nodes` outer-joined tables, each with `change_type` and
        `changed_fields` columns indicating what changed.
    """
    links = _diff_table(
        before.links_df,
        after.links_df,
        key="model_link_id",
        geometry_cols=LINKS_GEOMETRY_COLS,
        exclude_cols=LINKS_EXCLUDE_COLS,
    )
    nodes = _diff_table(
        before.nodes_df,
        after.nodes_df,
        key="model_node_id",
        geometry_cols=NODES_GEOMETRY_COLS,
        exclude_cols=NODES_EXCLUDE_COLS,
    )
    return RoadwayDiff(links=links, nodes=nodes)
