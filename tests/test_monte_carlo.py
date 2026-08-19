import numpy as np
import pytest

from strategy_robustness_kit.monte_carlo import max_drawdown, monte_carlo_drawdown


class TestMaxDrawdown:
    def test_monotonically_rising_curve_has_zero_drawdown(self):
        curve = np.array([100, 110, 120, 130])
        assert max_drawdown(curve) == pytest.approx(0.0)

    def test_known_drawdown_value(self):
        # Peak at 120, trough at 90 -> drawdown = (120-90)/120 = 0.25
        curve = np.array([100, 120, 90, 110])
        assert max_drawdown(curve) == pytest.approx(0.25)

    def test_uses_largest_drawdown_not_last(self):
        # First dip is worse than the final dip.
        curve = np.array([100, 200, 100, 180, 160])
        # peak 200 -> trough 100 = 0.5; peak 180 -> trough 160 = 0.111...
        assert max_drawdown(curve) == pytest.approx(0.5)


class TestMonteCarloDrawdown:
    def test_reproducible_with_seed(self):
        returns = np.array([0.02, -0.01, 0.03, -0.02, 0.01, -0.015])
        result_a = monte_carlo_drawdown(returns, n_simulations=200, seed=42)
        result_b = monte_carlo_drawdown(returns, n_simulations=200, seed=42)
        np.testing.assert_array_equal(result_a.max_drawdowns, result_b.max_drawdowns)

    def test_shuffle_never_exceeds_worst_case_ordering(self):
        # The worst possible drawdown from reordering a fixed multiset of
        # trades happens when every losing trade is placed consecutively
        # right after every winning trade. No shuffle can produce a
        # drawdown larger than that theoretical worst case.
        returns = np.array([0.05, -0.05, 0.05, -0.05, 0.02, -0.01])
        wins = np.sort(returns[returns >= 0])[::-1]
        losses = np.sort(returns[returns < 0])
        worst_case_curve = np.cumprod(1 + np.concatenate([wins, losses]))
        worst_case_dd = max_drawdown(worst_case_curve)

        result = monte_carlo_drawdown(returns, n_simulations=500, mode="shuffle", seed=1)
        assert np.all(result.max_drawdowns <= worst_case_dd + 1e-9)

    def test_p95_is_at_least_the_median(self):
        returns = np.array([0.03, -0.04, 0.02, -0.06, 0.05, -0.01, 0.04, -0.03])
        result = monte_carlo_drawdown(returns, n_simulations=2000, seed=7)
        assert result.p95 >= result.percentile(50)

    def test_bootstrap_mode_runs_and_returns_valid_range(self):
        returns = np.array([0.01, -0.02, 0.015, -0.01])
        result = monte_carlo_drawdown(returns, n_simulations=300, mode="bootstrap", seed=3)
        assert result.n_simulations == 300
        assert np.all(result.max_drawdowns >= 0.0)
        assert np.all(result.max_drawdowns <= 1.0)

    def test_raises_on_empty_returns(self):
        with pytest.raises(ValueError):
            monte_carlo_drawdown(np.array([]), n_simulations=10)

    def test_raises_on_unknown_mode(self):
        with pytest.raises(ValueError):
            monte_carlo_drawdown(np.array([0.01, -0.01]), n_simulations=10, mode="teleport")
