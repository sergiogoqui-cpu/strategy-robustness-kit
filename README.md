# strategy-robustness-kit

[![CI](https://github.com/sergiogoqui-cpu/strategy-robustness-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/sergiogoqui-cpu/strategy-robustness-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Statistical tools for asking the question backtests are bad at answering on their own: **is this Sharpe ratio real, or did I just get lucky finding it?**

A single backtest gives you one number and one equity curve. It can't tell you whether that number would survive a different random ordering of the same trades, whether it holds up out-of-sample across multiple time windows, or whether it only looks good because you tried 200 parameter combinations and kept the best one. This library implements four independent checks for exactly that gap, each usable on its own:

| Module | Question it answers |
|---|---|
| `bailey_lopez_de_prado` | Is the Sharpe ratio statistically distinguishable from noise, once corrected for how many configurations were tried? |
| `walk_forward` | Does performance hold up across multiple out-of-sample periods, or is it one lucky window? |
| `monte_carlo` | How bad could the drawdown have been, if the same trades had landed in a different order? |
| `cpcv` | Is the cross-validation leaking information through time-adjacent samples? |

## Why

I built the first version of this while hardening a personal MT5 trading bot — after a parameter search returns "OOS Sharpe 3.4," the next question is always *would 200 other random seeds have found something similar by chance?* Most backtesting frameworks stop at the raw metric. This is the layer that sits on top and asks whether the metric means anything, extracted into a standalone, dependency-light package.

## Install

```bash
pip install -e ".[dev]"   # from a clone; add [dev] only if you want pytest/ruff
```

Runtime dependencies are just `numpy` and `scipy`.

## Usage

### Deflated Sharpe Ratio — correcting for how many configs you tried

```python
from strategy_robustness_kit import deflated_sharpe_ratio

# You searched 200 parameter combinations and this was the best one:
# Sharpe 1.5 over 50 observations. sharpe_variance_across_trials must come
# from the actual distribution of Sharpe ratios across all 200 trials —
# don't substitute a guess.
result = deflated_sharpe_ratio(
    observed_sharpe=1.5,
    n_observations=50,
    n_trials=200,
    sharpe_variance_across_trials=0.02,
)
print(result.dsr)  # probability this beats the noise floor from 200 tries
print(result.sr0)  # the noise floor itself
```

A DSR above ~0.95 is the conventional bar for "probably not just the best of many random tries."

### Walk-forward validation — generic over your own strategy function

```python
from strategy_robustness_kit import run_walk_forward

def evaluate(train_slice, test_slice):
    # Fit/select parameters on train_slice only, then score on test_slice.
    # Return whatever out-of-sample metric you care about (Sharpe, return, ...).
    ...
    return out_of_sample_sharpe

result = run_walk_forward(price_series, train_size=252, test_size=63, evaluate=evaluate)
print(result.mean_metric, result.fraction_positive)
print(result.passes_consistency_gate(min_windows=5, min_fraction_positive=0.6))
```

### Monte Carlo drawdown — how bad could it have gone?

```python
from strategy_robustness_kit import monte_carlo_drawdown

result = monte_carlo_drawdown(trade_returns, n_simulations=5000, mode="shuffle", seed=42)
print(result.p95)  # drawdown exceeded in only 5% of reshuffled paths
```

### Purged, embargoed k-fold — cross-validation that doesn't leak through time

```python
from strategy_robustness_kit import purged_kfold_splits

for fold in purged_kfold_splits(n_samples=len(data), n_splits=5, purge_window=20, embargo_fraction=0.01):
    train, test = data[fold.train_indices], data[fold.test_indices]
    ...
```

## Roadmap

Open to contributions on any of these — see [CONTRIBUTING.md](CONTRIBUTING.md).
Check [issues labeled `good first issue`](https://github.com/sergiogoqui-cpu/strategy-robustness-kit/labels/good%20first%20issue)
for scoped starting points.

- [ ] Sortino ratio and other downside-deviation-adjusted metrics
- [ ] `python -m strategy_robustness_kit` CLI for one-off calculations without writing a script
- [ ] Full combinatorial CPCV (evaluate all group combinations, not just single-pass purged k-fold)
- [ ] Minimum Track Record Length (how many more observations until DSR crosses a target confidence)

## What this is not

It's not a backtesting engine, a strategy library, or a signal generator — those are project-specific and stay out of a shared toolkit on purpose. This only covers the statistics layer: given results you already computed, are they trustworthy?

## References

- Bailey, D. H., & Lopez de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.* Journal of Portfolio Management, 40(5), 94-107.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 7 (purged k-fold CV) and ch. 11-12 (backtest statistics, combinatorial CV).

## License

MIT — see [LICENSE](LICENSE).
