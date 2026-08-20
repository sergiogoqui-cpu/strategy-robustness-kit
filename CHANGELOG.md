# Changelog

## [0.1.0] - 2026-08-19

Initial release.

- `bailey_lopez_de_prado`: Probabilistic Sharpe Ratio, Deflated Sharpe Ratio, and the expected-max-Sharpe-under-null multiple-testing correction.
- `walk_forward`: rolling train/test window generation and a generic runner with consistency-gate helpers.
- `monte_carlo`: shuffle/bootstrap resampling of trade returns for drawdown tail-risk estimation.
- `cpcv`: purged, embargoed k-fold splitting for serially-correlated time series.
- 37 tests, ruff-clean, CI matrix across Python 3.10-3.12.
