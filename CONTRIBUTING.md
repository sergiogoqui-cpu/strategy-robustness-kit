# Contributing

Small, focused PRs are easiest to review and merge. A few guidelines:

## Setup

```bash
git clone https://github.com/sergiogoqui-cpu/strategy-robustness-kit.git
cd strategy-robustness-kit
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

## Before opening a PR

```bash
ruff check .
pytest --cov=strategy_robustness_kit --cov-report=term-missing
```

Both run in CI on every push, so a red run locally will be red there too.

## What belongs here

Statistics for evaluating backtest results you've already computed —
not a backtesting engine, strategy library, or signal generator. If a
change adds project-specific logic (a particular broker's API, a
specific strategy's parameters), it's probably out of scope; open an
issue first if you're unsure.

## Adding a new statistical method

- Cite the source (paper, book, chapter) in the module docstring, the
  way `bailey_lopez_de_prado.py` and `cpcv.py` do.
- Include the edge cases in tests: empty input, n=1, degenerate
  variance, etc. — see the `raises_on_*` tests in each test file for
  the existing pattern.
- Public functions need a docstring with `Args`/`Returns`/`Raises`
  sections; keep the style consistent with the rest of the module.

## Reporting a bug

Open an issue with the input that triggered it and the output you
expected vs. got. A minimal repro (a few lines) is much faster to fix
than a description.
