"""Diffing the GTFS tables of a transit network between two snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from ._diff_table import _diff_table
from .models import ChangeType, TransitDiff

if TYPE_CHECKING:
    from ..transit.network import TransitNetwork

# Primary keys of every table.  Used to match rows of before/after tables.
TABLE_KEYS: dict[str, str | list[str]] = {
    "agencies": "agency_id",
    "routes": "route_id",
    "stops": "stop_id",
    "trips": "trip_id",
    "shapes": ["shape_id", "shape_pt_sequence"],
    "frequencies": ["trip_id", "start_time"],
    "stop_times": ["trip_id", "stop_sequence"],
}

# Wrangler appends project name to rows the project card touches - that's not what we want to diff
EXCLUDE_COLS = ["projects"]

# Foreign keys for trip in child tables
TRIP_CHILD_TABLES: dict[str, str] = {
    "frequencies": "trip_id",
    "stop_times": "trip_id",
    "shapes": "shape_id",
}


def _trip_node_sequences(transit_net: TransitNetwork) -> dict[str, tuple[int, ...]]:
    """Returns {trip_id: (shape_model_node_id, ...)} describing each trip's routing.

    Used to detect "rerouted" trips: same `trip_id` in both snapshots, but a different
    sequence of network nodes.
    """
    shapes_sorted = transit_net.feed.shapes.sort_values(["shape_id", "shape_pt_sequence"])
    node_sequence_by_shape = shapes_sorted.groupby("shape_id")["shape_model_node_id"].apply(tuple)

    trips = transit_net.feed.trips[["trip_id", "shape_id"]].merge(
        node_sequence_by_shape.rename("node_sequence"), on="shape_id", how="left"
    )
    return dict(zip(trips["trip_id"], trips["node_sequence"], strict=True))


def _prefix_changed_fields(table_diff: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Prefixes each entry of `changed_fields` with its table name.

    For example, `headway_secs` becomes `frequencies.headway_secs`.
    """
    table_diff["changed_fields"] = table_diff["changed_fields"].apply(
        lambda fields: [f"{table_name}.{field}" for field in fields]
    )
    return table_diff


def _child_changes(table_diff: pd.DataFrame, link_col: str) -> pd.DataFrame:
    """Flattens a child table's diff into the changes to credit to the trips it belongs to.

    Returns one (`link_col`, `label`) row per changed field of each changed record, where
    `link_col` ties the record to its trip (or shape) and `label` is the changed field name.
    An added or deleted record has no changed fields, so it gets a single row with a null
    `label`.
    """
    changed = table_diff[table_diff["change_type"] != ChangeType.UNCHANGED.value]
    return pd.DataFrame(
        {link_col: changed[link_col].to_numpy(), "label": changed["changed_fields"].to_numpy()}
    ).explode("label")


def _roll_up_changes_to_trips(
    trips: pd.DataFrame, table_diffs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Adds changes found in the tables that belong to a trip to that trip's `changed_fields`.

    Only trips present in both snapshots are updated. A trip becomes `modified` when any of its
    child records changed.  Added or deleted trips have no fields to report in `changed_fields`.
    """
    # Map each shape_id to its trips, using the shape each trip had before and after
    trip_shapes = pd.concat(
        [
            trips[["trip_id", f"shape_id_{side}"]].rename(columns={f"shape_id_{side}": "shape_id"})
            for side in ("before", "after")
        ]
    ).dropna()

    # Collect every (trip_id, label) change from the child tables.
    child_change_tables = []
    for table_name, link_col in TRIP_CHILD_TABLES.items():
        changes = _child_changes(table_diffs[table_name], link_col)
        if link_col == "shape_id":
            changes = changes.merge(trip_shapes, on="shape_id")
        child_change_tables.append(changes[["trip_id", "label"]])
    child_changes = pd.concat(child_change_tables)
    # Trips with any child change (including added/deleted rows) vs. the named fields per trip.
    changed_trip_ids = set(child_changes["trip_id"])
    fields_by_trip = child_changes.dropna(subset=["label"]).groupby("trip_id")["label"].agg(set)

    # Merge the child fields into `changed_fields` of trips in both snapshots; added and deleted
    # trips are left as they are.
    in_both_mask = trips["change_type"].isin(
        [ChangeType.UNCHANGED.value, ChangeType.MODIFIED.value]
    )
    trips.loc[in_both_mask, "changed_fields"] = pd.Series(
        [
            sorted(set(own_fields) | fields_by_trip.get(trip_id, set()))
            for trip_id, own_fields in zip(
                trips.loc[in_both_mask, "trip_id"],
                trips.loc[in_both_mask, "changed_fields"],
                strict=True,
            )
        ],
        index=trips.index[in_both_mask],
    )
    # Re-classify: modified if the trip or any child record changed, otherwise unchanged.
    modified_mask = in_both_mask & (
        trips["changed_fields"].astype(bool) | trips["trip_id"].isin(changed_trip_ids)
    )
    trips.loc[in_both_mask, "change_type"] = ChangeType.UNCHANGED.value
    trips.loc[modified_mask, "change_type"] = ChangeType.MODIFIED.value
    return trips


def diff_transit(before: TransitNetwork, after: TransitNetwork) -> TransitDiff:
    """Diffs every GTFS table between a before/after snapshot.

    Each table is outer-joined on its key (see `TABLE_KEYS`) and gets a `change_type` and a
    `changed_fields` column.  An added or
    deleted row has no fields to report, but still makes the trip `modified`.

    The `trips` table also has a boolean `rerouted` column: True for trips present in both
    snapshots that follow a different sequence of `shape_model_node_id`s. A reroute adds and deletes 
    `shapes` and `stop_times` rows.  Re-routing currently adds nothing to `changed_fields`.

    Args:
        before: TransitNetwork snapshot taken before the project was applied.
        after: TransitNetwork snapshot taken after the project was applied.

    Returns:
        TransitDiff with one diffed table per GTFS table of the feed.
    """
    # Create one diff table per GTFS table, outer joining the before/after snapshots
    table_diffs = {
        table_name: _prefix_changed_fields(  # prefix the changed fields w/ GTFS table name
            _diff_table(
                before.feed.get_table(table_name),
                after.feed.get_table(table_name),
                key=TABLE_KEYS[table_name],
                exclude_cols=EXCLUDE_COLS,
            ),
            table_name,
        )
        for table_name in before.feed.table_names
    }

    # Set each trip's change_type and changed_fields given changes in child tables
    trips = _roll_up_changes_to_trips(table_diffs["trips"], table_diffs)

    # Detect rerouting via changes in shape_model_node_id tuples (node sequences)
    before_routing = _trip_node_sequences(before)
    after_routing = _trip_node_sequences(after)
    rerouted_trip_ids = {
        trip_id
        for trip_id in before_routing.keys() & after_routing.keys()
        if before_routing[trip_id] != after_routing[trip_id]
    }

    # Rerouted trips get their own flag with an empty change_field.  shape_pt_sequence is renumbered when routes
    # are edited, overwriting part of the join key and making the before/after shapes tables unmergable.  This is why there's
    # currently no reporting something like shapes.shape_model_node_id within the change_field
    trips["rerouted"] = trips["trip_id"].isin(rerouted_trip_ids)

    return TransitDiff(
        trips=table_diffs["trips"],
        frequencies=table_diffs["frequencies"],
        stop_times=table_diffs["stop_times"],
        shapes=table_diffs["shapes"],
        stops=table_diffs["stops"],
        routes=table_diffs["routes"],
        agencies=table_diffs.get("agencies"),
    )
