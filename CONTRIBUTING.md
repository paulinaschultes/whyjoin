# Contributing

Contributions of any size are welcome.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check . && mypy
```

- For a new feature, open an issue first so we can agree on the approach.
- Add a test that fails without your change.
- `report.rows` must equal what the library really returns. `tests/test_against_libraries.py`
  checks this with random tables.

## Good places to start

- Recognise another common difference between keys. Each one is a small function in
  `src/whyjoin/_fixes.py`.
- Show the report as a table in Jupyter.
- Make it faster for tables with many distinct keys.
- Support DuckDB relations.
