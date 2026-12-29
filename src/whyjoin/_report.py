"""The result of explaining a join."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import asdict, dataclass
from html import escape
from typing import Any, Literal

How = Literal["inner", "left", "right", "full"]
Relationship = Literal["1:1", "1:m", "m:1", "m:m"]
Key = tuple[Hashable, ...]


class JoinError(ValueError):
    """Raised by ``JoinReport.require`` when a join is not what you expected."""


@dataclass(frozen=True)
class Side:
    """What the join does to one of the two tables."""

    rows: int
    unmatched: int
    without_key: int
    repeated_keys: int
    unmatched_examples: tuple[Key, ...]
    repeated_examples: tuple[tuple[Key, int], ...]


@dataclass(frozen=True)
class Fix:
    """A change to the keys on both sides that gives unmatched left rows a partner.

    ``ambiguous`` counts the rows among them that would match several different right keys, such
    as ``a1`` when the right table has both ``A1`` and ``A1 ``.
    """

    steps: tuple[str, ...]
    rows: int
    ambiguous: int
    example: tuple[Key, Key] | None


@dataclass(frozen=True)
class JoinReport:
    """What a join will do. Print it to read it, or use the attributes in code.

    ``rows`` is the exact number of rows the join returns, or None when the key types conflict,
    because libraries then either raise an error or match nothing.
    """

    how: How
    on: tuple[tuple[str, str], ...]
    rows: int | None
    relationship: Relationship
    left: Side
    right: Side
    type_conflicts: tuple[tuple[str, str, str], ...]
    missing_keys_match: bool
    fixes: tuple[Fix, ...]

    def require(
        self,
        relationship: Relationship | None = None,
        *,
        max_unmatched: float | None = None,
        max_unmatched_right: float | None = None,
    ) -> JoinReport:
        """Raise ``JoinError`` unless the join is as expected, and return the report otherwise.

        ``relationship`` is ``"1:1"``, ``"1:m"``, ``"m:1"`` or ``"m:m"``. As in pandas, ``1`` means
        that keys on that side must not repeat, and ``m`` allows anything. ``max_unmatched`` is the
        highest acceptable share of left rows without a partner, from 0 to 1.
        """
        if relationship not in (None, "1:1", "1:m", "m:1", "m:m"):
            raise ValueError(f"Unknown relationship {relationship!r}. Use '1:1', '1:m', 'm:1'.")
        problems = [f"key types conflict ({c})" for c in map(_conflict, self.type_conflicts)]
        if relationship is not None:
            for name, side, limit in zip(
                ("left", "right"), (self.left, self.right), relationship.split(":"), strict=True
            ):
                if limit == "1" and side.repeated_keys:
                    problems.append(
                        f"expected {relationship}, but {_count(side.repeated_keys, 'key')} "
                        f"on the {name} repeat"
                    )
        for name, side, share in (
            ("left", self.left, max_unmatched),
            ("right", self.right, max_unmatched_right),
        ):
            if share is not None and side.unmatched > share * side.rows:
                problems.append(
                    f"{side.unmatched} of {_count(side.rows, f'{name} row')} have no match, "
                    f"more than the {share:.4g} allowed"
                )
        if problems:
            raise JoinError("; ".join(problems) + "\n\n" + str(self))
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the report as nested dictionaries, for logs."""
        return asdict(self)

    def __str__(self) -> str:
        """Return the report as text."""
        lines, notes, fixes = self._sections()
        if notes:
            lines += ["", *(f"- {note}" for note in notes)]
        else:
            lines += ["", "Every row has exactly one match."]
        if fixes:
            lines += ["", "What would help the unmatched left rows:", *(f"- {f}" for f in fixes)]
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Display the report as a table in a notebook."""
        summary, notes, fixes = self._sections()
        rows = [("Join", summary[0]), ("Rows", summary[1])]
        rows.extend(("Note", note) for note in notes or ["Every row has exactly one match."])
        rows.extend(("What would help the unmatched left rows", fix) for fix in fixes)
        body = "".join(
            f'<tr><th scope="row">{label}</th><td>{escape(value)}</td></tr>'
            for label, value in rows
        )
        return f"<table><tbody>{body}</tbody></table>"

    def _sections(self) -> tuple[list[str], list[str], list[str]]:
        on = ", ".join(a if a == b else f"{a} = {b}" for a, b in self.on)
        out = "cannot be joined as they are" if self.rows is None else _count(self.rows, "row")
        lines = [
            f"{self.how} join on {on}",
            f"{_count(self.left.rows, 'left row')} and {_count(self.right.rows, 'right row')}"
            f" -> {out}",
        ]
        notes = [f"Key types conflict: {_conflict(c)}." for c in self.type_conflicts]
        for name, side in (("left", self.left), ("right", self.right)):
            if side.unmatched:
                share = f"{side.unmatched / side.rows:.1%}"
                notes.append(
                    f"{_count(side.unmatched, f'{name} row')} ({share}) without a match"
                    + _examples(side.unmatched_examples)
                )
        for name, side in (("left", self.left), ("right", self.right)):
            if side.repeated_keys:
                shown = ", ".join(f"{_show(k)} x{n}" for k, n in side.repeated_examples)
                notes.append(f"{_count(side.repeated_keys, 'key')} repeated on the {name}: {shown}")
        if self.left.without_key and self.right.without_key and self.missing_keys_match:
            notes.append(
                f"{_count(self.left.without_key, 'left row')} with a missing key will match "
                f"{_count(self.right.without_key, 'right row')} with a missing key"
            )
        fixes = []
        for fix in self.fixes:
            line = f"{' + '.join(fix.steps)}: matches {_count(fix.rows, 'more row')}"
            if fix.example:
                line += f", such as {_show(fix.example[0])} with {_show(fix.example[1])}"
            if fix.ambiguous:
                line += f" ({fix.ambiguous} of them with several different right keys)"
            fixes.append(line)
        return lines, notes, fixes


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _conflict(conflict: tuple[str, str, str]) -> str:
    column, left, right = conflict
    return f"{column} is {left} on the left and {right} on the right"


def _show(key: Key) -> str:
    return repr(key[0]) if len(key) == 1 else "(" + ", ".join(map(repr, key)) + ")"


def _examples(keys: tuple[Key, ...]) -> str:
    return ": " + ", ".join(map(_show, keys)) if keys else ""
