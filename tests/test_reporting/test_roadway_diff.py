"""Tests for network_wrangler.reporting.roadway_diff."""

import copy

import pandas as pd
import pytest

from network_wrangler.reporting import ChangeType, diff_roadway


@pytest.fixture
def before_after(small_net):
    """Returns independent before/after copies of the `small` example roadway network."""
    before = copy.deepcopy(small_net)
    after = copy.deepcopy(small_net)
    return before, after


def test_diff_roadway_unchanged_network(before_after):
    """Checks that diffing a network against an unmodified copy of itself reports every link
    and node as unchanged.
    """
    before, after = before_after

    result = diff_roadway(before, after)

    assert (result.links["change_type"] == ChangeType.UNCHANGED.value).all()
    assert (result.nodes["change_type"] == ChangeType.UNCHANGED.value).all()


def test_diff_roadway_modified_link(before_after):
    """Checks that changing a scalar link attribute (lanes) is reported as a modified link with
    `lanes` in its changed_fields.
    """
    before, after = before_after
    link_id = after.links_df["model_link_id"].iloc[0]

    links_df = after.links_df.copy()
    links_df.loc[links_df["model_link_id"] == link_id, "lanes"] += 1
    after.links_df = links_df

    result = diff_roadway(before, after)
    changed_row = result.links.set_index("model_link_id").loc[link_id]

    assert changed_row["change_type"] == ChangeType.MODIFIED.value
    assert changed_row["changed_fields"] == ["lanes"]


def test_diff_roadway_deleted_link_and_added_node(before_after):
    """Checks that removing a link is reported as deleted, and adding a new node (not
    referenced by any link) is reported as added.
    """
    before, after = before_after
    deleted_link_id = after.links_df["model_link_id"].iloc[0]

    links_df = after.links_df[after.links_df["model_link_id"] != deleted_link_id].copy()
    after.links_df = links_df

    new_node = after.nodes_df.iloc[[0]].copy()
    new_node_id = int(after.nodes_df["model_node_id"].max()) + 1
    new_node["model_node_id"] = new_node_id
    nodes_df = pd.concat([after.nodes_df, new_node], ignore_index=True)
    after.nodes_df = nodes_df

    result = diff_roadway(before, after)

    deleted_row = result.links.set_index("model_link_id").loc[deleted_link_id]
    assert deleted_row["change_type"] == ChangeType.DELETED.value

    added_row = result.nodes.set_index("model_node_id").loc[new_node_id]
    assert added_row["change_type"] == ChangeType.ADDED.value


def test_diff_roadway_excludes_projects_metadata(before_after):
    """Checks that a change to the wrangler-managed `projects` column alone does not cause a
    link to be reported as modified.
    """
    before, after = before_after
    link_id = after.links_df["model_link_id"].iloc[0]

    links_df = after.links_df.copy()
    links_df.loc[links_df["model_link_id"] == link_id, "projects"] = "SomeProject"
    after.links_df = links_df

    result = diff_roadway(before, after)
    row = result.links.set_index("model_link_id").loc[link_id]

    assert row["change_type"] == ChangeType.UNCHANGED.value
