"""Tests for network_wrangler.reporting._diff_table."""

import pandas as pd
import pytest

from network_wrangler.reporting._diff_table import _diff_table, _values_equal


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (None, None, True),
        (float("nan"), float("nan"), True),
        ([], None, True),
        ({}, None, True),
        ([1, 2], [1, 2], True),
        ([1, 2], [1, 3], False),
        ({"a": 1}, {"a": 1}, True),
        ({"a": 1}, {"a": 2}, False),
        (3, 3, True),
        (3, 4, False),
        (3, None, False),
        ("foo", "foo", True),
        ("foo", "bar", False),
    ],
)
def test_values_equal(a, b, expected):
    """Checks that None/NaN/empty-list/empty-dict are all treated as equivalent "missing"
    values, and that otherwise equality falls back to normal Python `==` for lists, dicts,
    and scalars.
    """
    assert _values_equal(a, b) is expected


def test_diff_table_added_deleted_modified_unchanged():
    """Checks that _diff_table() correctly classifies each of the four possible outcomes in a
    single outer-merge: a record only in after_df (added), only in before_df (deleted), present
    in both with a changed scalar field (modified), and present in both with identical values
    including an identical list-valued field (unchanged).
    """
    before_df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "lanes": [2, 3, 4],
            "sc_price": [[{"value": 1}], None, [{"value": 2}]],
        }
    )
    after_df = pd.DataFrame(
        {
            "id": [1, 2, 4],
            "lanes": [2, 5, 1],
            "sc_price": [[{"value": 1}], None, [{"value": 9}]],
        }
    )

    result = _diff_table(before_df, after_df, key="id")
    result = result.set_index("id")

    # id=1: unchanged (lanes and sc_price both equal)
    assert result.loc[1, "change_type"] == "unchanged"
    assert result.loc[1, "changed_fields"] == []

    # id=2: modified (lanes changed, sc_price unchanged since both None)
    assert result.loc[2, "change_type"] == "modified"
    assert result.loc[2, "changed_fields"] == ["lanes"]

    # id=3: deleted (only in before)
    assert result.loc[3, "change_type"] == "deleted"
    assert result.loc[3, "changed_fields"] == []

    # id=4: added (only in after)
    assert result.loc[4, "change_type"] == "added"
    assert result.loc[4, "changed_fields"] == []


def test_diff_table_excludes_geometry_and_excluded_cols():
    """Checks that columns listed in `geometry_cols` or `exclude_cols` are never counted as a
    change, even when their before/after values genuinely differ -- confirming a record whose
    only differences are in excluded columns is still classified as unchanged.
    """
    before_df = pd.DataFrame({"id": [1], "geometry": ["before_geom"], "projects": ["ProjA"]})
    after_df = pd.DataFrame({"id": [1], "geometry": ["after_geom"], "projects": ["ProjA,ProjB"]})

    result = _diff_table(
        before_df, after_df, key="id", geometry_cols=["geometry"], exclude_cols=["projects"]
    )

    assert result.loc[0, "change_type"] == "unchanged"
    assert result.loc[0, "changed_fields"] == []


def test_diff_table_composite_key():
    """Checks that _diff_table() supports a composite key (e.g. `trip_id` + `start_time`,
    matching the GTFS frequencies table's primary key) rather than only a single column.
    """
    before_df = pd.DataFrame({"trip_id": ["a", "a"], "start_time": ["06:00", "09:00"], "headway_secs": [600, 900]})
    after_df = pd.DataFrame({"trip_id": ["a", "a"], "start_time": ["06:00", "09:00"], "headway_secs": [600, 300]})

    result = _diff_table(before_df, after_df, key=["trip_id", "start_time"])
    result = result.set_index("start_time")

    assert result.loc["06:00", "change_type"] == "unchanged"
    assert result.loc["09:00", "change_type"] == "modified"
    assert result.loc["09:00", "changed_fields"] == ["headway_secs"]
