"""Ways in which two keys can differ although they mean the same thing."""

from __future__ import annotations

import datetime as dt
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping
from decimal import Decimal
from numbers import Integral, Real

from ._report import Fix

Key = tuple[Hashable, ...]


def kind(value: object) -> str:
    """Name the type of a key in plain words."""
    if isinstance(value, str):
        return "text"
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, Integral):
        return "whole number"
    if isinstance(value, (Real, Decimal)):
        return "decimal number"
    if isinstance(value, dt.datetime):
        return "date and time" if value.tzinfo is None else "date and time with time zone"
    if isinstance(value, dt.date):
        return "date"
    return type(value).__name__


def _as_text(value: Hashable) -> Hashable:
    if isinstance(value, str):
        return re.sub(r"^(-?\d+)\.0+$", r"\1", value) if "." in value else value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (Real, Decimal)):
        if math.isfinite(value) and value == int(value):
            return str(int(value))
        return str(value)
    if isinstance(value, dt.datetime):
        if value.tzinfo is None and value.time() == dt.time():
            return value.date().isoformat()
        return value.isoformat(sep=" ")
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


def _on_text(change: Callable[[str], str]) -> Callable[[Hashable], Hashable]:
    return lambda value: change(value) if isinstance(value, str) else value


def _unicode(text: str) -> str:
    return text if text.isascii() else unicodedata.normalize("NFKC", text)


def _spaces(text: str) -> str:
    return " ".join(text.replace("\u200b", "").split())


def _zeros(text: str) -> str:
    return text.lstrip("0") or "0" if text[:1] == "0" and text.isdecimal() else text


# Applied in this order. Types come first so that the text rules also see converted values.
STEPS: dict[str, Callable[[Hashable], Hashable]] = {
    "convert both sides to the same type": _as_text,
    "normalise Unicode (NFKC)": _on_text(_unicode),
    "remove extra spaces": _on_text(_spaces),
    "ignore upper and lower case": _on_text(str.casefold),
    "remove leading zeros": _on_text(_zeros),
}


def _change(key: Key, steps: Iterable[str]) -> Key:
    for step in steps:
        key = tuple([STEPS[step](value) for value in key])
    return key


def find_fixes(lost: Mapping[Key, int], right: Mapping[Key, int]) -> tuple[Fix, ...]:
    """Try each step, and the smallest useful combination, on the unmatched left keys.

    ``lost`` and ``right`` count the rows per key.
    """
    if not lost or not right:
        return ()

    # Most keys are beyond help. Set them aside by comparing the loosest form of every key, so
    # that only promising keys go through each step. Two rounds let a step undo what hid from an
    # earlier one, such as the ".0" in "1.0 ".
    loosest = [*STEPS, *STEPS]
    lost_forms = {key: _change(key, loosest) for key in lost}
    wanted = set(lost_forms.values())
    right_forms = {key: form for key in right if (form := _change(key, loosest)) in wanted}
    reachable = set(right_forms.values())
    lost = {key: count for key, count in lost.items() if lost_forms[key] in reachable}

    def attempt(steps: tuple[str, ...]) -> Fix:
        targets: dict[Key, list[Key]] = defaultdict(list)
        for key in right_forms:
            targets[_change(key, steps)].append(key)
        rows = ambiguous = 0
        example: tuple[Key, Key] | None = None
        for key, count in lost.items():
            found = targets.get(_change(key, steps))
            if found:
                rows += count
                ambiguous += count if len(found) > 1 else 0
                example = example or (key, found[0])
        return Fix(steps, rows, ambiguous, example)

    singles = [fix for step in STEPS if (fix := attempt((step,))).rows]
    everything = attempt(tuple(STEPS))
    if everything.rows > max((fix.rows for fix in singles), default=0):
        for step in STEPS:  # Drop every step that the combination does not need.
            fewer = attempt(tuple(s for s in everything.steps if s != step))
            if fewer.rows == everything.rows:
                everything = fewer
        singles.append(everything)
    return tuple(sorted(singles, key=lambda fix: (-fix.rows, len(fix.steps))))
