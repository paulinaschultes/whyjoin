"""The predicted row count must equal what each library really returns."""

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from whyjoin import explain

TEXT = st.sampled_from(["a", "A", "a ", "b", "", None])
FLOATS = st.sampled_from([0.0, 1.0, 2.5, float("nan"), None])
INTS = st.sampled_from([0, 1, 2, None])


def join_pandas(a, b, on, how):
    return len(a.merge(b, on=on, how="outer" if how == "full" else how))


def join_polars(a, b, on, how):
    return a.join(b, on=on, how=how).height


def join_pyarrow(a, b, on, how):
    kinds = {"left": "left outer", "right": "right outer", "full": "full outer", "inner": "inner"}
    return a.join(b, on, join_type=kinds[how]).num_rows


LIBRARIES = {
    "pandas": (pd.DataFrame, join_pandas),
    "polars": (lambda d: pl.DataFrame(d, strict=False), join_polars),
    "pyarrow": (pa.table, join_pyarrow),
}


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize("library", LIBRARIES)
@given(data=st.data())
@settings(max_examples=60, deadline=None)
def test_rows(library, how, data):
    make, join = LIBRARIES[library]
    keys = data.draw(
        st.sampled_from([TEXT, INTS] if library == "pyarrow" else [TEXT, FLOATS, INTS])
    )
    rows = st.lists(st.tuples(keys, st.sampled_from(["x", "y", None])), min_size=1, max_size=8)
    # A leading row of real values keeps each column's type the same on both sides.
    first = {TEXT: "a", FLOATS: 1.0, INTS: 1}[keys]
    left, right = ([(first, "x"), *data.draw(rows)] for _ in range(2))
    a = make({"k": [r[0] for r in left], "g": [r[1] for r in left], "l": [1] * len(left)})
    b = make({"k": [r[0] for r in right], "g": [r[1] for r in right], "r": [1] * len(right)})
    for on in (["k"], ["k", "g"]):
        assert explain(a, b, on=on, how=how).rows == join(a, b, on, how)
