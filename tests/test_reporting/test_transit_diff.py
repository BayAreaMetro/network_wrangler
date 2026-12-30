"""Tests for network_wrangler.reporting.transit_diff.

Cases are limited to what the `examples/stpaul` transit project cards produce: headway edits on
`frequencies` and routing changes that add and delete `shapes` and `stop_times` rows.
"""

import copy

import pandas as pd
import pytest

from network_wrangler.reporting import ChangeType, diff_transit


@pytest.fixture
def before_after(small_transit_net, small_net):
    """Returns independent before/after copies of the `small` example transit network.

    Both are linked to the `small` roadway network, whose node locations the trip lines use.
    """
    before = copy.deepcopy(small_transit_net)
    after = copy.deepcopy(small_transit_net)
    before.road_net = small_net
    after.road_net = small_net
    return before, after


def test_diff_transit_unchanged_network(before_after):
    """Checks that an unmodified copy of a transit network reports no changes.

    Every trip and frequency should be unchanged and no trip should be rerouted. This guards
    against false positives, such as rows flagged as changed only because of unmatched keys
    or the roll-up logic, which the tests of real changes would not catch.
    """
    before, after = before_after

    result = diff_transit(before, after)

    assert (result.trips["change_type"] == ChangeType.UNCHANGED.value).all()
    assert not result.trips["rerouted"].any()
    assert (result.frequencies["change_type"] == ChangeType.UNCHANGED.value).all()
    assert result.trips["geometry"].isna().all()
    assert result.trips["rerouted_geometry"].isna().all()


def test_diff_transit_modified_frequency(before_after):
    """Checks that a changed headway is reported on its frequency and rolled up onto its trip.

    This is what the headway project cards produce. The trip row itself is untouched, but its
    frequency change is rolled up onto it, prefixed by the table name.
    """
    before, after = before_after

    frequencies_df = after.feed.frequencies.copy()
    frequencies_df.loc[frequencies_df["trip_id"] == "blue-2", "headway_secs"] = 1200
    after.feed.frequencies = frequencies_df

    result = diff_transit(before, after)

    freq_row = result.frequencies.set_index("trip_id").loc["blue-2"]
    assert freq_row["change_type"] == ChangeType.MODIFIED.value
    assert freq_row["changed_fields"] == ["frequencies.headway_secs"]

    trips = result.trips.set_index("trip_id")
    assert trips.loc["blue-2", "change_type"] == ChangeType.MODIFIED.value
    assert trips.loc["blue-2", "changed_fields"] == ["frequencies.headway_secs"]
    assert trips.loc["blue-1", "change_type"] == ChangeType.UNCHANGED.value

    # Headway-only change: the modified trip has its own line, and no rerouted line
    assert trips.loc["blue-2", "geometry"].geom_type == "LineString"
    assert pd.isna(trips.loc["blue-2", "rerouted_geometry"])
    assert pd.isna(trips.loc["blue-1", "geometry"])


def test_diff_transit_rerouted_trip(before_after):
    """Checks that a routing change flags the trip as rerouted without naming a changed field.

    A routing change adds a node and renumbers `shape_pt_sequence` and `stop_sequence`, so the
    before and after `shapes` and `stop_times` rows do not match on their keys. They are reported
    as deleted and added rows, which add no `changed_fields`, but still make the trip `modified`.
    """
    before, after = before_after

    shapes_df = after.feed.shapes
    other_shapes = shapes_df[shapes_df["shape_id"] != "shape1"]
    new_shape1 = shapes_df[shapes_df["shape_id"] == "shape1"].iloc[[0, 0, 1]].copy()
    new_shape1["shape_model_node_id"] = [1, 3, 2]
    new_shape1["shape_pt_sequence"] = [11, 12, 13]
    after.feed.shapes = pd.concat([other_shapes, new_shape1], ignore_index=True)

    stop_times_df = after.feed.stop_times
    other_stop_times = stop_times_df[stop_times_df["trip_id"] != "blue-1"]
    new_blue_1 = stop_times_df[stop_times_df["trip_id"] == "blue-1"].iloc[[0, 0, 1]].copy()
    new_blue_1["stop_id"] = [1, 3, 2]
    new_blue_1["stop_sequence"] = [11, 12, 13]
    after.feed.stop_times = pd.concat([other_stop_times, new_blue_1], ignore_index=True)

    result = diff_transit(before, after)

    trips = result.trips.set_index("trip_id")
    assert trips.loc["blue-1", "rerouted"]
    assert trips.loc["blue-1", "change_type"] == ChangeType.MODIFIED.value
    assert trips.loc["blue-1", "changed_fields"] == []
    assert not trips.loc["blue-2", "rerouted"]
    assert trips.loc["blue-2", "change_type"] == ChangeType.UNCHANGED.value

    assert (result.shapes["change_type"] == ChangeType.ADDED.value).sum() == 3
    assert (result.shapes["change_type"] == ChangeType.DELETED.value).sum() == 2
    assert (result.stop_times["change_type"] == ChangeType.ADDED.value).sum() == 3
    assert (result.stop_times["change_type"] == ChangeType.DELETED.value).sum() == 2

    # Original line goes through nodes 1, 2; the rerouted line through 1, 3, 2
    assert len(trips.loc["blue-1", "geometry"].coords) == 2
    assert len(trips.loc["blue-1", "rerouted_geometry"].coords) == 3
    assert pd.isna(trips.loc["blue-2", "geometry"])
    assert pd.isna(trips.loc["blue-2", "rerouted_geometry"])
