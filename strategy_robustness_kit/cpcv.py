"""Purged k-fold cross-validation with embargo, for serially-correlated (time-series) data.

Ordinary k-fold CV assumes observations are independent. Financial time
series aren't: a training sample right next to a test sample is
informative about it purely through temporal proximity (autocorrelation,
overlapping lookback windows), which leaks information and inflates
out-of-sample scores. This implements the purging + embargo scheme from
Lopez de Prado, "Advances in Financial Machine Learning" (2018), ch. 7:

    - Purge: drop training observations whose label/feature window
      overlaps the test fold's time range.
    - Embargo: additionally drop a small buffer of training observations
      immediately *after* the test fold, since post-test information can
      leak backward into features computed with trailing windows.

This module implements single purged-and-embargoed k-fold splitting —
the combinatorial extension (evaluating all C(N, k) group combinations
per Lopez de Prado's full CPCV) is a straightforward loop over this
function's fold groupings and is left to the caller, since it multiplies
compute cost and most users start with plain purged k-fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    train_indices: np.ndarray
    test_indices: np.ndarray


def purged_kfold_splits(
    n_samples: int,
    n_splits: int,
    embargo_fraction: float = 0.01,
    purge_window: int = 0,
) -> list[Fold]:
    """Generate purged, embargoed k-fold splits over `n_samples` time-ordered observations.

    Args:
        n_samples: total number of observations.
        n_splits: number of folds (k). Each fold's test set is one
            contiguous 1/k-th block of the series.
        embargo_fraction: fraction of `n_samples` to additionally exclude
            from training immediately after each test block, as a
            fraction of total length (e.g. 0.01 embargoes 1% of the
            series after each test block).
        purge_window: number of observations to purge from training on
            *both* sides of each test block, in addition to the embargo.
            Set this to (at least) the length of the longest lookback
            window used by your features/labels, so no training sample
            whose window overlaps the test period survives.

    Returns:
        List of Fold objects (train_indices, test_indices as integer
        arrays), one per split, in fold order.

    Raises:
        ValueError: if n_splits < 2, n_samples < n_splits, or
            embargo_fraction is outside [0, 1).
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n_samples < n_splits:
        raise ValueError("n_samples must be >= n_splits")
    if not (0.0 <= embargo_fraction < 1.0):
        raise ValueError("embargo_fraction must be in [0, 1)")

    indices = np.arange(n_samples)
    fold_bounds = np.array_split(indices, n_splits)
    embargo = int(n_samples * embargo_fraction)

    folds: list[Fold] = []
    for test_block in fold_bounds:
        test_start, test_end = int(test_block[0]), int(test_block[-1]) + 1

        purge_start = max(0, test_start - purge_window)
        purge_end = min(n_samples, test_end + purge_window + embargo)

        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[purge_start:purge_end] = False

        folds.append(
            Fold(
                train_indices=indices[train_mask],
                test_indices=indices[test_start:test_end],
            )
        )

    return folds
