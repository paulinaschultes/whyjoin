"""Find out why a join lost or duplicated rows, and what would fix it."""

from ._explain import explain
from ._report import Fix, JoinError, JoinReport, Side

__version__ = "0.1.0"

__all__ = ["Fix", "JoinError", "JoinReport", "Side", "explain"]
