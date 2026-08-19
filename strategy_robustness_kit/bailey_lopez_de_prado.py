"""Deflated Sharpe Ratio (DSR) and Probabilistic Sharpe Ratio (PSR).

Implements the estimators from:
    Bailey, D. H., & Lopez de Prado, M. (2014).
    "The Deflated Sharpe Ratio: Correcting for Selection Bias,
    Backtest Overfitting, and Non-Normality."
    Journal of Portfolio Management, 40(5), 94-107.

PSR answers: given the observed Sharpe ratio and return-series statistics
(sample size, skewness, kurtosis), what is the probability the *true*
Sharpe ratio exceeds a benchmark SR*?

DSR extends PSR by setting SR* to the expected maximum Sharpe ratio you'd
observe by chance alone after testing N independent strategy variants
(the "backtest overfitting" correction) — it answers whether a Sharpe
ratio that looks good only because you tried many configurations is
actually just noise.

Both return a probability in [0, 1]; values above 0.95 are the
conventional bar for "statistically not explained by luck alone."
"""

from __future__ import annotations

from dataclasses import dataclass
from math import e as euler_e

import numpy as np
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    benchmark_sharpe: float,
    n_observations: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Probability that the true Sharpe ratio exceeds `benchmark_sharpe`.

    Args:
        observed_sharpe: sample Sharpe ratio (SR_hat), in the same period
            units as the return series used to estimate skew/kurtosis
            (e.g. daily SR from daily returns — do not mix an annualized
            SR with a per-observation n).
        benchmark_sharpe: the SR you're testing against (SR*). Use 0 to
            test "is this strategy better than doing nothing."
        n_observations: number of return observations (n).
        skewness: sample skewness (gamma_3) of the return series.
            0.0 assumes a symmetric distribution.
        kurtosis: sample kurtosis (gamma_4, NOT excess kurtosis — a
            normal distribution has kurtosis 3.0, not 0.0).

    Returns:
        PSR in [0, 1]. 0.95 is the conventional significance bar.

    Raises:
        ValueError: if n_observations < 2.
    """
    if n_observations < 2:
        raise ValueError("n_observations must be >= 2 to estimate variance")

    numerator = (observed_sharpe - benchmark_sharpe) * np.sqrt(n_observations - 1)
    denominator = np.sqrt(
        1.0
        - skewness * observed_sharpe
        + ((kurtosis - 1.0) / 4.0) * observed_sharpe**2
    )
    if denominator <= 0:
        # Degenerate higher-moment combination; the return distribution's
        # skew/kurtosis make the variance-of-SR estimate non-positive.
        return float("nan")

    return float(stats.norm.cdf(numerator / denominator))


def expected_max_sharpe_under_null(
    n_trials: int, sharpe_variance_across_trials: float
) -> float:
    """Expected maximum Sharpe ratio observed by chance across N independent trials.

    This is the multiple-testing correction at the heart of DSR: if you
    backtest N variants of a strategy and none of them have genuine skill
    (true SR = 0), the *best* of the N will still show a positive Sharpe
    ratio just from sampling noise. This function estimates how large
    that noise-driven maximum is expected to be, so DSR can discount it.

    Args:
        n_trials: number of independent strategy configurations tested (N).
        sharpe_variance_across_trials: variance of the Sharpe ratios
            observed across those N trials (Var[SR_n]).

    Returns:
        SR0 — the expected maximum Sharpe ratio under the null of no skill.

    Raises:
        ValueError: if n_trials < 1 or sharpe_variance_across_trials < 0.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if sharpe_variance_across_trials < 0:
        raise ValueError("sharpe_variance_across_trials must be >= 0")
    if n_trials == 1:
        # No multiple-testing correction with a single trial.
        return 0.0

    sigma_sr = np.sqrt(sharpe_variance_across_trials)
    inv_cdf_a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    inv_cdf_b = stats.norm.ppf(1.0 - 1.0 / (n_trials * euler_e))

    return float(
        sigma_sr
        * ((1.0 - EULER_MASCHERONI) * inv_cdf_a + EULER_MASCHERONI * inv_cdf_b)
    )


@dataclass(frozen=True)
class DeflatedSharpeResult:
    dsr: float
    sr0: float
    """Expected max Sharpe ratio under the null (the deflation benchmark)."""
    observed_sharpe: float
    n_trials: int
    n_observations: int


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_observations: int,
    n_trials: int,
    sharpe_variance_across_trials: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> DeflatedSharpeResult:
    """Deflated Sharpe Ratio: PSR against the multiple-testing null, SR0.

    Use this instead of a raw PSR-vs-zero test whenever the strategy
    being evaluated was selected as the best of several backtested
    variants (parameter sweeps, walk-forward candidate search, an
    optimizer run) — the ordinary Sharpe ratio of "the best config I
    found" is systematically inflated by how many configs you tried.

    Args:
        observed_sharpe: Sharpe ratio of the selected (best) strategy.
        n_observations: number of return observations backing that SR.
        n_trials: how many independent configurations were tried before
            selecting this one (N). Use 1 if this was the only strategy
            evaluated (DSR then reduces to a plain PSR-vs-zero test).
        sharpe_variance_across_trials: variance of the Sharpe ratios
            across the N trials. If you only have the winning trial's
            SR, this cannot be computed honestly — do not substitute an
            arbitrary constant; re-run the search recording every trial's
            SR instead.
        skewness: sample skewness of the winning strategy's returns.
        kurtosis: sample kurtosis (not excess) of the winning strategy's
            returns.

    Returns:
        DeflatedSharpeResult with the DSR probability and the SR0
        benchmark it was measured against.
    """
    sr0 = expected_max_sharpe_under_null(n_trials, sharpe_variance_across_trials)
    dsr = probabilistic_sharpe_ratio(
        observed_sharpe=observed_sharpe,
        benchmark_sharpe=sr0,
        n_observations=n_observations,
        skewness=skewness,
        kurtosis=kurtosis,
    )
    return DeflatedSharpeResult(
        dsr=dsr,
        sr0=sr0,
        observed_sharpe=observed_sharpe,
        n_trials=n_trials,
        n_observations=n_observations,
    )
