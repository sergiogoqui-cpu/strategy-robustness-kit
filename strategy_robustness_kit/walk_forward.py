"""Walk-forward validation: rolling train/test windows over a time-ordered series.

Generic over the strategy being tested — this module only owns the
windowing and result-aggregation logic. The caller supplies a function
that takes (train_slice, test_slice) and returns a metric (e.g. an
out-of-sample Sharpe ratio, return, or any float you want averaged and
checked for consistency across windows).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


class Window(NamedTuple):
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def walk_forward_windows(
    n_samples: int,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
) -> list[Window]:
    """Generate rolling (train, test) index windows over `n_samples` observations.

    Each window's train slice is [train_start, train_end) and test slice
    is [test_start, test_end), with test immediately following train
    (no lookahead). Windows roll forward by `step_size` (default:
    `test_size`, i.e. non-overlapping test periods).

    Args:
        n_samples: total number of time-ordered observations available.
        train_size: number of observations in each training window.
        test_size: number of observations in each out-of-sample test window.
        step_size: how far the window advances each iteration. Defaults
            to `test_size` (contiguous, non-overlapping test periods).

    Returns:
        List of Window namedtuples with integer index boundaries, in
        chronological order. Empty if `n_samples < train_size + test_size`.

    Raises:
        ValueError: if train_size, test_size, or step_size are not positive.
    """
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be positive")
    step = step_size if step_size is not None else test_size
    if step <= 0:
        raise ValueError("step_size must be positive")

    windows: list[Window] = []
    train_start = 0
    while train_start + train_size + test_size <= n_samples:
        train_end = train_start + train_size
        test_end = train_end + test_size
        windows.append(Window(train_start, train_end, train_end, test_end))
        train_start += step

    return windows


@dataclass
class WalkForwardResult:
    windows: list[Window]
    test_metrics: list[float]
    """One metric per window, in the same order as `windows`."""

    @property
    def mean_metric(self) -> float:
        return float(np.mean(self.test_metrics)) if self.test_metrics else float("nan")

    @property
    def std_metric(self) -> float:
        return float(np.std(self.test_metrics, ddof=1)) if len(self.test_metrics) > 1 else 0.0

    @property
    def n_positive_windows(self) -> int:
        return sum(1 for m in self.test_metrics if m > 0)

    @property
    def fraction_positive(self) -> float:
        return self.n_positive_windows / len(self.test_metrics) if self.test_metrics else float("nan")

    def passes_consistency_gate(
        self, min_windows: int = 5, min_fraction_positive: float = 0.6
    ) -> bool:
        """Cheap robustness heuristic: enough windows, and most of them profitable.

        A strategy with one spectacular window and four losers can still
        have a good mean metric — this catches that shape, which a
        single aggregate Sharpe ratio would hide.
        """
        return (
            len(self.windows) >= min_windows
            and self.fraction_positive >= min_fraction_positive
        )


def run_walk_forward(
    data: Sequence,
    train_size: int,
    test_size: int,
    evaluate: Callable[[Sequence, Sequence], float],
    step_size: int | None = None,
) -> WalkForwardResult:
    """Slice `data` into rolling windows and score each test slice with `evaluate`.

    Args:
        data: a time-ordered, indexable sequence (list, numpy array,
            pandas Series/DataFrame — anything sliceable by integer
            position).
        train_size: observations per training window.
        test_size: observations per out-of-sample test window.
        evaluate: called once per window as `evaluate(train_slice,
            test_slice)`; must return a single float metric (e.g. the
            out-of-sample Sharpe ratio computed on the test slice, after
            fitting/selecting parameters on the train slice only).
        step_size: window advance step; defaults to `test_size`.

    Returns:
        WalkForwardResult with per-window metrics and aggregate stats.
    """
    windows = walk_forward_windows(len(data), train_size, test_size, step_size)
    metrics = [
        evaluate(data[w.train_start : w.train_end], data[w.test_start : w.test_end])
        for w in windows
    ]
    return WalkForwardResult(windows=windows, test_metrics=metrics)
