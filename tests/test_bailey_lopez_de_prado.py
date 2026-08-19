import math

import pytest

from strategy_robustness_kit.bailey_lopez_de_prado import (
    deflated_sharpe_ratio,
    expected_max_sharpe_under_null,
    probabilistic_sharpe_ratio,
)


class TestProbabilisticSharpeRatio:
    def test_psr_at_benchmark_is_one_half(self):
        # When observed SR equals the benchmark exactly, the numerator is
        # zero, so PSR = Phi(0) = 0.5 regardless of sample size/moments.
        psr = probabilistic_sharpe_ratio(
            observed_sharpe=1.0, benchmark_sharpe=1.0, n_observations=252
        )
        assert psr == pytest.approx(0.5, abs=1e-9)

    def test_psr_increases_with_more_observations(self):
        low_n = probabilistic_sharpe_ratio(
            observed_sharpe=1.0, benchmark_sharpe=0.0, n_observations=30
        )
        high_n = probabilistic_sharpe_ratio(
            observed_sharpe=1.0, benchmark_sharpe=0.0, n_observations=500
        )
        assert high_n > low_n

    def test_psr_bounded_in_unit_interval(self):
        psr = probabilistic_sharpe_ratio(
            observed_sharpe=5.0, benchmark_sharpe=-5.0, n_observations=1000
        )
        assert 0.0 <= psr <= 1.0

    def test_negative_skew_penalizes_psr_for_positive_sharpe(self):
        # For a positive observed Sharpe, negative skew (crash risk) should
        # lower confidence relative to the symmetric case. Use moderate
        # SR/n so PSR sits well inside (0, 1) instead of saturating at the
        # float64 ceiling, where the two cases would be indistinguishable.
        symmetric = probabilistic_sharpe_ratio(
            observed_sharpe=0.15, benchmark_sharpe=0.0, n_observations=40, skewness=0.0
        )
        neg_skew = probabilistic_sharpe_ratio(
            observed_sharpe=0.15, benchmark_sharpe=0.0, n_observations=40, skewness=-1.0
        )
        assert 0.0 < neg_skew < symmetric < 1.0

    def test_raises_on_insufficient_observations(self):
        with pytest.raises(ValueError):
            probabilistic_sharpe_ratio(1.0, 0.0, n_observations=1)


class TestExpectedMaxSharpeUnderNull:
    def test_zero_variance_gives_zero_sr0(self):
        sr0 = expected_max_sharpe_under_null(n_trials=50, sharpe_variance_across_trials=0.0)
        assert sr0 == pytest.approx(0.0)

    def test_single_trial_has_no_correction(self):
        sr0 = expected_max_sharpe_under_null(n_trials=1, sharpe_variance_across_trials=0.25)
        assert sr0 == 0.0

    def test_more_trials_raises_the_null_benchmark(self):
        few = expected_max_sharpe_under_null(n_trials=5, sharpe_variance_across_trials=0.1)
        many = expected_max_sharpe_under_null(n_trials=500, sharpe_variance_across_trials=0.1)
        assert many > few

    def test_raises_on_invalid_inputs(self):
        with pytest.raises(ValueError):
            expected_max_sharpe_under_null(n_trials=0, sharpe_variance_across_trials=0.1)
        with pytest.raises(ValueError):
            expected_max_sharpe_under_null(n_trials=10, sharpe_variance_across_trials=-1.0)


class TestDeflatedSharpeRatio:
    def test_single_trial_reduces_to_psr_vs_zero(self):
        result = deflated_sharpe_ratio(
            observed_sharpe=1.2,
            n_observations=252,
            n_trials=1,
            sharpe_variance_across_trials=0.0,
        )
        expected = probabilistic_sharpe_ratio(1.2, 0.0, 252)
        assert result.dsr == pytest.approx(expected)
        assert result.sr0 == 0.0

    def test_more_trials_deflates_the_same_observed_sharpe(self):
        # Moderate SR/n so DSR sits inside (0, 1) rather than saturating,
        # where "best of 5" vs "best of 200" would be indistinguishable.
        few_trials = deflated_sharpe_ratio(
            observed_sharpe=0.3,
            n_observations=50,
            n_trials=5,
            sharpe_variance_across_trials=0.02,
        )
        many_trials = deflated_sharpe_ratio(
            observed_sharpe=0.3,
            n_observations=50,
            n_trials=200,
            sharpe_variance_across_trials=0.02,
        )
        # Same raw performance, but "best of 200 tries" should look less
        # impressive than "best of 5 tries" once deflated.
        assert many_trials.dsr < few_trials.dsr
        assert many_trials.sr0 > few_trials.sr0

    def test_result_carries_inputs_through(self):
        result = deflated_sharpe_ratio(
            observed_sharpe=0.8,
            n_observations=100,
            n_trials=10,
            sharpe_variance_across_trials=0.02,
        )
        assert result.observed_sharpe == 0.8
        assert result.n_trials == 10
        assert result.n_observations == 100
        assert not math.isnan(result.dsr)
