# whyjoin

whyjoin tells you why joining two tables lost or duplicated rows, and what would fix it. It works
with pandas, Polars and PyArrow tables.

```python
import pandas as pd
from whyjoin import explain

orders = pd.DataFrame({"customer": ["C1", "C2", "C3", "c4 ", None, "C9"]})
customers = pd.DataFrame({"customer": ["C1", "C2", "C2", "C3", "C4", None]})

print(explain(orders, customers, on="customer"))
```

```text
left join on customer
6 left rows and 6 right rows -> 7 rows

- 2 left rows (33.3%) without a match: 'C9', 'c4 '
- 1 right row (16.7%) without a match: 'C4'
- 1 key repeated on the right: 'C2' x2
- 1 left row with a missing key will match 1 right row with a missing key

What would help the unmatched left rows:
- remove extra spaces + ignore upper and lower case: matches 1 more row, such as 'c4 ' with 'C4'
```

whyjoin does not change your tables or do the join. You keep using `merge` or `join` as before.

In Jupyter, put `explain(orders, customers, on="customer")` at the end of a cell to see the
report as a table. Use `print(...)` for the text version shown above.

## Install

```bash
pip install whyjoin
```

It needs Python 3.10 or newer. Its only dependency is
[narwhals](https://github.com/narwhals-dev/narwhals), which has none of its own.

## Stop a pipeline when a join goes wrong

```python
explain(orders, customers, on="customer").require("m:1", max_unmatched=0.05)
```

This raises `JoinError`, with the full report, if a customer appears twice on the right or if more
than 5% of the orders have no customer. Otherwise it returns the report.

The relationship is written as in pandas: `"1:1"`, `"1:m"`, `"m:1"` or `"m:m"`, where `1` means
that keys on that side must not repeat.

## What it looks for

For left rows without a match, whyjoin tries these changes on both sides. It reports how many rows
each one would match, and the smallest combination that matches the most:

- Convert both sides to the same type, such as `42` and `"42"`, or a date and its text.
- Normalise Unicode, such as `ü` written as one or two characters.
- Remove extra spaces, including non-breaking ones.
- Ignore upper and lower case.
- Remove leading zeros, such as `"01067"` and `"1067"`.

If a change would make a row match several different right keys, the report says so. A suggested
change is not always right: `"01067"` and `"1067"` can be two different codes.

## Use the numbers

```python
report = explain(orders, customers, left_on="customer", right_on="customer", how="inner")
report.rows  # exact number of rows the join returns
report.relationship  # "1:m"
report.left.unmatched  # left rows without a match
report.fixes[0].steps  # the most helpful change
report.to_dict()  # everything, for your logs
```

`report.rows` follows the rules of the library you use. For example, pandas joins missing keys to
each other, while Polars and PyArrow do not. The tests compare it with the real join in all three.
It is `None` if the key types cannot be joined.

## Limits

- Every distinct key becomes a Python object. A million distinct keys on each side take
  several seconds, much longer than the join itself.
- Polars `LazyFrame`s must be collected first.
- Joining on a pandas index is not supported. Call `reset_index()` first.
- pandas refuses to join a numeric column that is entirely empty to a text column. whyjoin does not
  notice this.

## Alternatives

[pandas-mergeguard](https://pypi.org/project/pandas-mergeguard/) is a good choice if you only use
pandas and want a wrapper that checks and merges in one call.

## Contributing

Bug reports are welcome, above all joins that whyjoin explained wrongly or could not explain. See
[CONTRIBUTING.md](https://github.com/paulinaschultes/whyjoin/blob/main/CONTRIBUTING.md).

[MIT license](https://github.com/paulinaschultes/whyjoin/blob/main/LICENSE)
