# Contributing

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

- A change to how a rule is picked needs `python bench/design.py 80` before and after. Do not tune on
  the kept-aside sweeps: they have been scored.
- A new rule needs a test that compares it, decision by decision, with the library it comes from.
- Say so if a simpler method wins.
- No data files in pull requests.
