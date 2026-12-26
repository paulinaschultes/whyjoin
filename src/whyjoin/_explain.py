"""Work out what a join will do from the keys alone, without joining."""

from __future__ import annotations

import heapq
from collections.abc import Hashable, Sequence
from typing import Any

import narwhals as nw

from ._fixes import find_fixes, kind
from ._report import How, JoinReport, Key, Side

_COUNT = "__whyjoin_count"
_NAN = float("nan")  # One shared object, so that it equals itself as part of a key.


def explain(
    left: Any,
    right: Any,
    on: str | Sequence[str] | None = None,
    *,
    left_on: str | Sequence[str] | None = None,
    right_on: str | Sequence[str] | None = None,
    how: How = "left",
    examples: int = 3,
) -> JoinReport:
    """Explain what joining two tables on some columns will do, without joining them.

    Both tables must come from the same library: pandas, Polars or PyArrow. Name the key columns
    with ``on``, or with ``left_on`` and ``right_on`` if they differ. ``examples`` limits how many
    keys are listed for each problem.
    """
    if how not in ("inner", "left", "right", "full"):
        raise ValueError(f"Unknown join {how!r}. Use 'inner', 'left', 'right' or 'full'.")
    if on is not None and (left_on is not None or right_on is not None):
        raise ValueError("Pass either on, or left_on and right_on.")
    left_names = _names(on if on is not None else left_on)
    right_names = _names(on if on is not None else right_on)
    if not left_names or len(left_names) != len(right_names):
        raise ValueError("Name the same number of key columns on both sides, and at least one.")

    left_frame = nw.from_native(left, eager_only=True)
    right_frame = nw.from_native(right, eager_only=True)
    if left_frame.implementation is not right_frame.implementation:
        raise TypeError("Both tables must come from the same library.")
    # pandas joins missing keys to each other. SQL, Polars and PyArrow do not.
    missing_match = left_frame.implementation.is_pandas_like()
    left_keys = _count_keys(left_frame, left_names, "left", missing_match)
    right_keys = _count_keys(right_frame, right_names, "right", missing_match)

    if left_frame.implementation.is_pyarrow():  # Even int32 and int64 do not join.
        conflicts = tuple(
            (_pair(a, b), str(ours), str(theirs))
            for a, b in zip(left_names, right_names, strict=True)
            if (ours := left_frame.schema[a]) != (theirs := right_frame.schema[b])
        )
    else:
        conflicts = _type_conflicts(
            left_names, right_names, left_keys, right_keys, left_frame, right_frame
        )

    def partners(key: Key, other: dict[Key, int]) -> int:
        if conflicts or (not missing_match and None in key):
            return 0
        return other.get(key, 0)

    pairs = sum(n * partners(key, right_keys) for key, n in left_keys.items())
    left_lost = {key: n for key, n in left_keys.items() if not partners(key, right_keys)}
    right_lost = {key: n for key, n in right_keys.items() if not partners(key, left_keys)}
    rows = pairs
    if how in ("left", "full"):
        rows += sum(left_lost.values())
    if how in ("right", "full"):
        rows += sum(right_lost.values())

    left_side = _side(left_keys, left_lost, examples)
    right_side = _side(right_keys, right_lost, examples)
    relationship = f"{'m' if left_side.repeated_keys else '1'}:" + (
        "m" if right_side.repeated_keys else "1"
    )
    return JoinReport(
        how=how,
        on=tuple(zip(left_names, right_names, strict=True)),
        rows=None if conflicts else rows,
        relationship=relationship,  # type: ignore[arg-type]
        left=left_side,
        right=right_side,
        type_conflicts=conflicts,
        missing_keys_match=missing_match,
        fixes=find_fixes(
            {key: n for key, n in left_lost.items() if None not in key},
            {key: n for key, n in right_keys.items() if None not in key},
        ),
    )


def _names(columns: str | Sequence[str] | None) -> list[str]:
    return [columns] if isinstance(columns, str) else list(columns or ())


def _count_keys(
    frame: nw.DataFrame[Any], names: list[str], side: str, nan_is_missing: bool
) -> dict[Key, int]:
    """Count the rows per distinct key, with missing values as None."""
    absent = [name for name in names if name not in frame.columns]
    if absent:
        raise KeyError(f"The {side} table has no column {', '.join(map(repr, absent))}.")
    if len(set(names)) < len(names):
        raise ValueError(f"A key column is named twice for the {side} table.")
    grouped = frame.select(names).group_by(names).agg(nw.len().alias(_COUNT))

    def clean(value: Hashable) -> Hashable:
        if value is None or type(value).__name__ in ("NAType", "NaTType"):
            return None
        if isinstance(value, float) and value != value:
            return None if nan_is_missing else _NAN
        return value

    counts: dict[Key, int] = {}
    for row in grouped.select([*names, _COUNT]).iter_rows():
        key = tuple([v if type(v) is str or type(v) is int else clean(v) for v in row[:-1]])
        try:
            counts[key] = counts.get(key, 0) + int(row[-1])
        except TypeError as error:
            raise TypeError(
                f"The key columns of the {side} table must hold single values, not lists."
            ) from error
    return counts


def _pair(left: str, right: str) -> str:
    return left if left == right else f"{left} = {right}"


def _type_conflicts(
    left_names: list[str],
    right_names: list[str],
    left: dict[Key, int],
    right: dict[Key, int],
    left_frame: nw.DataFrame[Any],
    right_frame: nw.DataFrame[Any],
) -> tuple[tuple[str, str, str], ...]:
    """List the key columns whose two sides have no type in common.

    In pandas, whole numbers, decimal numbers and true/false can join each other.
    """
    numbers_mix = left_frame.implementation.is_pandas_like()
    numbers = {"whole number", "decimal number", "true/false"}

    def kinds(keys: dict[Key, int], index: int) -> set[str]:
        one_of_each = {type(key[index]): key[index] for key in keys if key[index] is not None}
        return {kind(value) for value in one_of_each.values()}

    def numeric_kind(frame: nw.DataFrame[Any], name: str) -> set[str]:
        dtype = frame.schema[name]
        if dtype.is_integer():
            return {"whole number"}
        if dtype.is_float():
            return {"decimal number"}
        return set()

    conflicts = []
    for index, (a, b) in enumerate(zip(left_names, right_names, strict=True)):
        ours, theirs = kinds(left, index), kinds(right, index)
        # pandas checks the dtype of an all-missing numeric key, but skips empty tables.
        if numbers_mix and left and right:
            if not ours and theirs == {"text"}:
                ours = numeric_kind(left_frame, a)
            elif not theirs and ours == {"text"}:
                theirs = numeric_kind(right_frame, b)
        joinable = ours & theirs or (numbers_mix and ours & numbers and theirs & numbers)
        if ours and theirs and not joinable:
            conflicts.append(
                (_pair(a, b), " and ".join(sorted(ours)), " and ".join(sorted(theirs)))
            )
    return tuple(conflicts)


def _side(keys: dict[Key, int], lost: dict[Key, int], examples: int) -> Side:
    def most_common(counts: dict[Key, int]) -> list[tuple[Key, int]]:
        return heapq.nsmallest(examples, counts.items(), key=lambda item: (-item[1], repr(item[0])))

    repeated = {key: n for key, n in keys.items() if n > 1 and None not in key}
    return Side(
        rows=sum(keys.values()),
        unmatched=sum(lost.values()),
        without_key=sum(n for key, n in keys.items() if None in key),
        repeated_keys=len(repeated),
        unmatched_examples=tuple(key for key, _ in most_common(lost)),
        repeated_examples=tuple(most_common(repeated)),
    )
