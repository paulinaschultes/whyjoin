import datetime as dt
import json

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from whyjoin import JoinError, explain


@pytest.fixture(params=[pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"])
def frame(request):
    return request.param


def fixes(report):
    return {fix.steps: (fix.rows, fix.ambiguous) for fix in report.fixes}


def test_counts(frame):
    left = frame({"id": ["a", "a", "b", "c"]})
    right = frame({"id": ["a", "b", "b", "z"]})
    report = explain(left, right, on="id")
    assert report.rows == 5
    assert report.relationship == "m:m"
    assert (report.left.unmatched, report.right.unmatched) == (1, 1)
    assert report.left.unmatched_examples == (("c",),)
    assert report.right.repeated_examples == ((("b",), 2),)


def test_clean_join(frame):
    table = frame({"id": [1, 2]})
    report = explain(table, table, on="id")
    assert report.relationship == "1:1"
    assert "Every row has exactly one match." in str(report)
    assert report.require("1:1", max_unmatched=0, max_unmatched_right=0) is report


@pytest.mark.parametrize(
    ("ours", "theirs", "step"),
    [
        ("a1 ", "a1", "remove extra spaces"),
        ("a\u00a01", "a 1", "remove extra spaces"),
        ("A1", "a1", "ignore upper and lower case"),
        ("007", "7", "remove leading zeros"),
        ("Mu\u0308ller", "M\u00fcller", "normalise Unicode (NFKC)"),
    ],
)
def test_single_fixes(frame, ours, theirs, step):
    report = explain(frame({"id": [ours, "same"]}), frame({"id": [theirs, "same"]}), on="id")
    assert fixes(report)[(step,)] == (1, 0)


def test_smallest_combination_is_suggested(frame):
    report = explain(frame({"id": ["A1 ", "B2"]}), frame({"id": ["a1", "b2"]}), on="id")
    both = ("remove extra spaces", "ignore upper and lower case")
    assert fixes(report) == {both: (2, 0), ("ignore upper and lower case",): (1, 0)}
    assert report.fixes[0].steps == both


def test_ambiguous_fix_is_marked(frame):
    both = explain(frame({"id": ["aB"]}), frame({"id": ["AB", "ab"]}), on="id")
    assert fixes(both) == {("ignore upper and lower case",): (1, 1)}
    assert "several different right keys" in str(both)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ([1, 2], ["1", "3"]),
        ([1.0, 2.0], ["1", "3"]),
        (["1.0", "2.0"], [1, 3]),
        ([dt.date(2024, 1, 5)] * 2, ["2024-01-05", "x"]),
        ([dt.datetime(2024, 1, 5)] * 2, ["2024-01-05", "x"]),
    ],
)
def test_type_conflicts(frame, ours, theirs):
    report = explain(frame({"id": ours}), frame({"id": theirs}), on="id")
    assert report.rows is None
    assert len(report.type_conflicts) == 1
    assert report.fixes[0].steps == ("convert both sides to the same type",)
    with pytest.raises(JoinError, match="key types conflict"):
        report.require()


def test_missing_keys():
    data = {"id": ["a", None, None]}
    in_pandas = explain(pd.DataFrame(data), pd.DataFrame(data), on="id")
    assert in_pandas.rows == 5
    assert "will match" in str(in_pandas)
    in_polars = explain(pl.DataFrame(data), pl.DataFrame(data), on="id")
    assert (in_polars.rows, in_polars.left.without_key) == (3, 2)
    assert in_polars.relationship == "1:1"


def test_require(frame):
    left, right = frame({"id": ["a", "b", "c", "d"]}), frame({"id": ["a", "a", "b", "c"]})
    report = explain(left, right, on="id")
    report.require("1:m", max_unmatched=0.25)
    with pytest.raises(JoinError, match="expected m:1, but 1 key on the right repeat"):
        report.require("m:1")
    with pytest.raises(JoinError, match="1 of 4 left rows have no match"):
        report.require(max_unmatched=0.2)
    with pytest.raises(ValueError, match="Unknown relationship"):
        report.require("one-to-one")


def test_different_names_and_several_columns(frame):
    left = frame({"id": ["a", "a"], "year": [1, 2]})
    right = frame({"key": ["a", "A"], "y": [1, 2]})
    report = explain(left, right, left_on=["id", "year"], right_on=["key", "y"], how="inner")
    assert report.rows == 1
    assert report.fixes[0].example == (("a", 2), ("A", 2))
    assert str(report).startswith("inner join on id = key, year = y")


def test_empty_tables(frame):
    empty, full = frame({"id": [1]})[:0], frame({"id": [1]})
    assert explain(empty, full, on="id").rows == 0
    assert explain(full, empty, on="id").rows == 1
    str(explain(empty, empty, on="id").require("1:1", max_unmatched=0))


def test_to_dict_is_plain_data(frame):
    report = explain(frame({"id": ["a "]}), frame({"id": ["a"]}), on="id")
    assert json.loads(json.dumps(report.to_dict()))["fixes"][0]["rows"] == 1


def test_mistakes(frame):
    table = frame({"id": [1]})
    with pytest.raises(KeyError, match="right table has no column 'nope'"):
        explain(table, table, left_on="id", right_on="nope")
    with pytest.raises(ValueError, match="either on"):
        explain(table, table, on="id", left_on="id")
    with pytest.raises(ValueError, match="same number"):
        explain(table, table, left_on="id")
    with pytest.raises(ValueError, match="Unknown join"):
        explain(table, table, on="id", how="outer")
    with pytest.raises(TypeError, match="same library"):
        explain(pd.DataFrame({"id": [1]}), pl.DataFrame({"id": [1]}), on="id")
    with pytest.raises(TypeError):
        explain(pl.LazyFrame({"id": [1]}), pl.LazyFrame({"id": [1]}), on="id")


def test_spaces_do_not_hide_other_differences(frame):
    report = explain(frame({"id": ["1.0 "]}), frame({"id": ["1.0"]}), on="id")
    assert fixes(report)[("remove extra spaces",)] == (1, 0)


def test_pandas_types_that_join():
    def column(values, dtype=None):
        return pd.DataFrame({"id": pd.Series(values, dtype=dtype)})

    for left, right in [
        (column([1, None], "Int64"), column([1, 2])),
        (column(["a", "b"], "category"), column(["b"], "category")),
        (column([True, False]), column([1, 0])),
        (column([1, "2"], object), column(["1", "2"], object)),
        (column(pd.to_datetime(["2024-01-01", None])), column(pd.to_datetime([None]))),
    ]:
        assert explain(left, right, on="id").rows == len(left.merge(right, on="id", how="left"))


def test_strict_libraries_do_not_mix_numbers():
    whole, decimal = pl.DataFrame({"id": [1]}), pl.DataFrame({"id": [1.0]})
    with pytest.raises(pl.exceptions.SchemaError):
        whole.join(decimal, on="id")
    assert explain(whole, decimal, on="id").rows is None
    narrow = pa.table({"id": pa.array([1], pa.int32())})
    wide = pa.table({"id": pa.array([1], pa.int64())})
    with pytest.raises(pa.ArrowInvalid):
        narrow.join(wide, "id")
    report = explain(narrow, wide, on="id")
    assert report.type_conflicts == (("id", "Int32", "Int64"),)
    assert report.fixes[0].rows == 1


def test_list_keys_are_refused():
    table = pl.DataFrame({"id": [[1]]})
    with pytest.raises(TypeError, match="single values"):
        explain(table, table, on="id")


@pytest.mark.parametrize(
    ("dtype", "label"), [("float64", "decimal number"), ("Int64", "whole number")]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_pandas_all_missing_numeric_key_against_text(dtype, label, reverse):
    numeric = pd.DataFrame({"id": pd.Series([None, None], dtype=dtype)})
    text = pd.DataFrame({"id": ["a", None]})
    left, right = (text, numeric) if reverse else (numeric, text)
    with pytest.raises(ValueError):
        left.merge(right, on="id", how="left")
    report = explain(left, right, on="id")
    assert report.rows is None
    expected = ("text", label) if reverse else (label, "text")
    assert report.type_conflicts == (("id", *expected),)


@pytest.mark.parametrize("values", [[], [None, None]])
def test_pandas_missing_numeric_key_still_joins(values):
    left = pd.DataFrame({"id": pd.Series(values, dtype=float)})
    right = pd.DataFrame({"id": [1.0, None] if values else ["a", None]})
    assert explain(left, right, on="id").rows == len(left.merge(right, on="id", how="left"))
