import numpy as np
import pytest

from strategy_robustness_kit.cpcv import purged_kfold_splits


class TestPurgedKFoldSplits:
    def test_test_sets_partition_the_full_range(self):
        folds = purged_kfold_splits(n_samples=100, n_splits=5, embargo_fraction=0.0)
        all_test_indices = np.concatenate([f.test_indices for f in folds])
        assert sorted(all_test_indices) == list(range(100))

    def test_no_overlap_between_train_and_test_within_a_fold(self):
        folds = purged_kfold_splits(n_samples=100, n_splits=5, embargo_fraction=0.02)
        for fold in folds:
            assert set(fold.train_indices).isdisjoint(set(fold.test_indices))

    def test_embargo_removes_samples_immediately_after_test_block(self):
        no_embargo = purged_kfold_splits(n_samples=100, n_splits=5, embargo_fraction=0.0)
        with_embargo = purged_kfold_splits(n_samples=100, n_splits=5, embargo_fraction=0.05)
        # More embargo should never leave more training data available.
        for fold_a, fold_b in zip(no_embargo, with_embargo):
            assert len(fold_b.train_indices) <= len(fold_a.train_indices)

    def test_purge_window_removes_samples_on_both_sides_of_test_block(self):
        folds = purged_kfold_splits(
            n_samples=100, n_splits=5, embargo_fraction=0.0, purge_window=5
        )
        for fold in folds:
            test_start, test_end = fold.test_indices[0], fold.test_indices[-1]
            for idx in fold.train_indices:
                # No training index should fall within purge_window of the
                # test block's boundaries.
                assert not (test_start - 5 <= idx < test_start)
                assert not (test_end < idx <= test_end + 5)

    def test_raises_on_too_few_splits(self):
        with pytest.raises(ValueError):
            purged_kfold_splits(n_samples=100, n_splits=1)

    def test_raises_when_samples_fewer_than_splits(self):
        with pytest.raises(ValueError):
            purged_kfold_splits(n_samples=3, n_splits=5)

    def test_raises_on_invalid_embargo_fraction(self):
        with pytest.raises(ValueError):
            purged_kfold_splits(n_samples=100, n_splits=5, embargo_fraction=1.0)
        with pytest.raises(ValueError):
            purged_kfold_splits(n_samples=100, n_splits=5, embargo_fraction=-0.1)
