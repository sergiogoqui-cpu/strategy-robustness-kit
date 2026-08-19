"""Monte Carlo resampling of trade returns to estimate drawdown risk.

A single backtest gives you *one* equity curve — one particular ordering
of wins and losses. Monte Carlo resampling asks: if the same set of
trade outcomes had happened in a different order (or the same
distribution generated new outcomes), how bad could the drawdown have
been? This surfaces tail risk that the realized backtest path may not
have hit by luck.

Two resampling modes are supported:
    "shuffle"    — permute the observed trade returns (preserves the
                   exact empirical distribution, just reorders it).
    "bootstrap"  — sample observed trade returns with replacement
                   (also varies which trades occur, not just their order).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


def max_drawdown(equity_curve: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of an equity curve, as a positive fraction.

    Args:
        equity_curve: cumulative equity values (must be > 0 throughout;
            e.g. `starting_capital * np.cumprod(1 + returns)`).

    Returns:
        Max drawdown as a positive fraction (0.20 means a 20% drawdown).
    """
    running_peak = np.maximum.accumulate(equity_curve)
    drawdown = (running_peak - equity_curve) / running_peak
    return float(np.max(drawdown))


@dataclass(frozen=True)
class MonteCarloResult:
    max_drawdowns: np.ndarray
    """Max drawdown observed in each simulated path."""
    n_simulations: int

    def percentile(self, q: float) -> float:
        """Max drawdown at percentile `q` (0-100) across simulated paths."""
        return float(np.percentile(self.max_drawdowns, q))

    @property
    def p95(self) -> float:
        """The drawdown exceeded in only 5% of simulated paths — a common risk gate."""
        return self.percentile(95)

    @property
    def mean(self) -> float:
        return float(np.mean(self.max_drawdowns))


def monte_carlo_drawdown(
    trade_returns: np.ndarray,
    n_simulations: int = 5000,
    mode: Literal["shuffle", "bootstrap"] = "shuffle",
    starting_equity: float = 1.0,
    seed: int | None = None,
) -> MonteCarloResult:
    """Simulate equity paths by resampling observed trade returns, and measure drawdowns.

    Args:
        trade_returns: 1D array of per-trade returns (fractional, e.g.
            0.01 for +1%, -0.005 for -0.5%) from a single backtest, in
            their original chronological order.
        n_simulations: number of resampled paths to generate.
        mode: "shuffle" reorders the exact observed trades (same
            distribution, different sequence); "bootstrap" samples with
            replacement (also varies trade composition, typically
            produces a wider — more conservative — drawdown tail).
        starting_equity: starting capital for the simulated equity curves;
            only affects absolute levels, not the fractional drawdowns
            returned.
        seed: optional RNG seed for reproducibility.

    Returns:
        MonteCarloResult holding the max drawdown from each simulated path.

    Raises:
        ValueError: if trade_returns is empty or n_simulations < 1.
    """
    trade_returns = np.asarray(trade_returns, dtype=float)
    if trade_returns.size == 0:
        raise ValueError("trade_returns must be non-empty")
    if n_simulations < 1:
        raise ValueError("n_simulations must be >= 1")

    rng = np.random.default_rng(seed)
    n_trades = trade_returns.size
    drawdowns = np.empty(n_simulations)

    for i in range(n_simulations):
        if mode == "shuffle":
            path_returns = rng.permutation(trade_returns)
        elif mode == "bootstrap":
            path_returns = rng.choice(trade_returns, size=n_trades, replace=True)
        else:
            raise ValueError(f"unknown mode: {mode!r} (expected 'shuffle' or 'bootstrap')")

        equity_curve = starting_equity * np.cumprod(1.0 + path_returns)
        drawdowns[i] = max_drawdown(equity_curve)

    return MonteCarloResult(max_drawdowns=drawdowns, n_simulations=n_simulations)
