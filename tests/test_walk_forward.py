import numpy as np
import pytest

from strategy_robustness_kit.walk_forward import (
    run_walk_forward,
    walk_forward_windows,
)


class TestWalkForwardWindows:
    def test_basic_non_overlapping_windows(self):
        windows = walk_forward_windows(n_samples=100, train_size=50, test_size=20)
        assert windows[0] == (0, 50, 50, 70)
        assert windows[1] == (20, 70, 70, 90)
        # A third window would need indices up to 110, which exceeds 100.
        assert len(windows) == 2

    def test_no_windows_when_data_too_short(self):
        windows = walk_forward_windows(n_samples=10, train_size=50, test_size=20)
        assert windows == []

    def test_custom_step_size(self):
        windows = walk_forward_windows(
            n_samples=100, train_size=30, test_size=10, step_size=5
        )
        assert windows[0].train_start == 0
        assert windows[1].train_start == 5
        # Every window's test immediately follows its train, no gap/overlap.
        for w in windows:
            assert w.test_start == w.train_end

    def test_raises_on_non_positive_sizes(self):
        with pytest.raises(ValueError):
            walk_forward_windows(100, train_size=0, test_size=10)
        with pytest.raises(ValueError):
            walk_forward_windows(100, train_size=10, test_size=-5)


class TestRunWalkForward:
    def test_evaluate_called_once_per_window_with_correct_slices(self):
        data = list(range(100))
        calls = []

        def evaluate(train, test):
            calls.append((list(train), list(test)))
            return float(np.mean(test))

        result = run_walk_forward(data, train_size=50, test_size=20, evaluate=evaluate)

        assert len(calls) == 2
        assert calls[0] == (list(range(50)), list(range(50, 70)))
        assert result.test_metrics[0] == pytest.approx(np.mean(range(50, 70)))

    def test_aggregate_stats(self):
        data = list(range(100))
        result = run_walk_forward(
            data, train_size=20, test_size=20, evaluate=lambda tr, te: 1.0
        )
        assert result.mean_metric == pytest.approx(1.0)
        assert result.fraction_positive == pytest.approx(1.0)
        assert result.n_positive_windows == len(result.windows)

    def test_consistency_gate_fails_with_too_few_windows(self):
        data = list(range(60))
        result = run_walk_forward(
            data, train_size=20, test_size=20, evaluate=lambda tr, te: 1.0
        )
        assert result.passes_consistency_gate(min_windows=5) is False

    def test_consistency_gate_fails_with_mostly_losing_windows(self):
        outcomes = iter([1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
        data = list(range(140))
        result = run_walk_forward(
            data, train_size=10, test_size=20, evaluate=lambda tr, te: next(outcomes)
        )
        assert result.passes_consistency_gate(min_windows=5, min_fraction_positive=0.6) is False

    def test_empty_data_yields_nan_aggregates(self):
        result = run_walk_forward([], train_size=10, test_size=5, evaluate=lambda tr, te: 1.0)
        assert result.windows == []
        assert np.isnan(result.mean_metric)
