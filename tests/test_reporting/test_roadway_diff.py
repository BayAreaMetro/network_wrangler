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


def test_diff_roadway_added_and_deleted_links(before_after):
    """Checks that removing a link is reported as deleted, adding a link between existing nodes
    is reported as added, and no node is reported as changed.
    """
    before, after = before_after
    deleted_link_id = after.links_df["model_link_id"].iloc[0]

    new_link = after.links_df.iloc[[1]].copy()
    new_link_id = int(after.links_df["model_link_id"].max()) + 1
    new_link["model_link_id"] = new_link_id

    links_df = after.links_df[after.links_df["model_link_id"] != deleted_link_id]
    after.links_df = pd.concat([links_df, new_link], ignore_index=True)

    result = diff_roadway(before, after)
    links_by_id = result.links.set_index("model_link_id")

    assert links_by_id.loc[deleted_link_id, "change_type"] == ChangeType.DELETED.value
    assert links_by_id.loc[new_link_id, "change_type"] == ChangeType.ADDED.value
    assert (result.nodes["change_type"] == ChangeType.UNCHANGED.value).all()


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
