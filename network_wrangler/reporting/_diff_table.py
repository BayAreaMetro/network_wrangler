"""Shared helpers for diffing two snapshots of the same table (before/after a project applied)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .models import ChangeType


def _is_missing(value: Any) -> bool:
    """Returns True if value should be treated as "no value" for comparison purposes."""
    if value is None:
        return True
    if isinstance(value, (list, dict)):
        return len(value) == 0
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _values_equal(a: Any, b: Any) -> bool:
    """Element-wise equality check that treats None/NaN/empty-list/empty-dict as equivalent.

    Needed because scalar `!=` comparisons on a pandas Series raise or misbehave on columns
    containing unhashable values like lists or dicts (e.g. `sc_lanes`, `access`).

    Args:
        a: first value to compare.
        b: second value to compare.

    Returns:
        True if the two values should be considered equal for diffing purposes.
    """
    a_missing = _is_missing(a)
    b_missing = _is_missing(b)
    if a_missing or b_missing:
        return a_missing == b_missing
    return a == b


def _diff_table(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    key: str | list[str],
    geometry_cols: list[str] | None = None,
    exclude_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Outer-joins before/after snapshots of a table and classifies how each record changed.

    Columns present in only one of `before_df`/`after_df` (e.g. an optional/nullable field that
    was never populated in one snapshot) are treated as missing (NaN) in the other snapshot, so
    they're still compared rather than silently excluded from change detection.

    Args:
        before_df: table snapshot taken before the project was applied.
        after_df: table snapshot taken after the project was applied.
        key: column name, or list of column names, that uniquely identifies a record.
        geometry_cols: geometry columns to carry through but exclude from change detection.
        exclude_cols: additional columns to exclude from change detection (e.g. wrangler-managed
            metadata like `projects` or index columns).

    Returns:
        Outer-joined DataFrame with `_before`/`_after` suffixed columns (for columns present in
        both tables) plus `change_type` (one of `ChangeType` values) and `changed_fields`
        (list of column names that differ, only populated for `modified` records).
    """
    key_cols = [key] if isinstance(key, str) else list(key)
    geometry_cols = geometry_cols or []
    exclude_cols = exclude_cols or []

    all_cols = set(before_df.columns) | set(after_df.columns)
    missing_in_before = all_cols - set(before_df.columns)
    missing_in_after = all_cols - set(after_df.columns)
    if missing_in_before:
        before_df = before_df.assign(**dict.fromkeys(missing_in_before))
    if missing_in_after:
        after_df = after_df.assign(**dict.fromkeys(missing_in_after))

    merged = before_df.merge(
        after_df,
        on=key_cols,
        how="outer",
        suffixes=("_before", "_after"),
        indicator=True,
        validate="one_to_one",
    )

    compare_cols = sorted(all_cols - set(key_cols) - set(geometry_cols) - set(exclude_cols))

    def _row_changed_fields(row: pd.Series) -> list[str]:
        if row["_merge"] != "both":
            return []
        return [
            c for c in compare_cols if not _values_equal(row[f"{c}_before"], row[f"{c}_after"])
        ]

    merged["changed_fields"] = merged.apply(_row_changed_fields, axis=1)

    change_type_by_merge = {
        "left_only": ChangeType.DELETED.value,
        "right_only": ChangeType.ADDED.value,
    }
    merged["change_type"] = merged["_merge"].map(change_type_by_merge)
    both_mask = merged["_merge"] == "both"
    merged.loc[both_mask, "change_type"] = merged.loc[both_mask, "changed_fields"].apply(
        lambda fields: ChangeType.MODIFIED.value if fields else ChangeType.UNCHANGED.value
    )

    return merged.drop(columns="_merge")
