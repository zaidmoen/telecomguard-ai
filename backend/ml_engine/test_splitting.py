from unittest import TestCase

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from ml_engine.data_loader import LoadedDataset, load_dataset
from ml_engine.splitting import split_dataset


class SplitDatasetTests(TestCase):
    def test_curated_dataset_uses_disjoint_stratified_partitions(self):
        dataset = load_dataset("curated/telco_churn.csv", "Churn")
        X_train, X_test, y_train, y_test = split_dataset(dataset)

        self.assertEqual(len(X_train), 4930)
        self.assertEqual(len(X_test), 2113)
        self.assertTrue(X_train.index.intersection(X_test.index).empty)
        self.assertEqual(set(X_train.index) | set(X_test.index), set(dataset.features.index))

        for features, target in ((X_train, y_train), (X_test, y_test)):
            self.assertTrue(features.index.equals(target.index))
            assert_frame_equal(features, dataset.features.loc[features.index])
            assert_series_equal(target, dataset.target.loc[target.index])
            self.assertEqual(set(target.unique()), {0, 1})
            self.assertAlmostEqual(target.mean(), dataset.target.mean(), delta=1 / len(target))

    def test_same_dataset_reproduces_the_exact_split(self):
        dataset = LoadedDataset(
            features=pd.DataFrame({"feature": range(100)}),
            target=pd.Series([0] * 80 + [1] * 20),
            metadata={},
        )

        first = split_dataset(dataset)
        second = split_dataset(dataset)
        assert_frame_equal(first.X_train, second.X_train)
        assert_frame_equal(first.X_test, second.X_test)
        assert_series_equal(first.y_train, second.y_train)
        assert_series_equal(first.y_test, second.y_test)
        self.assertEqual(first.y_train.value_counts().to_dict(), {0: 56, 1: 14})
        self.assertEqual(first.y_test.value_counts().to_dict(), {0: 24, 1: 6})

    def test_mismatched_indices_are_rejected(self):
        dataset = LoadedDataset(
            features=pd.DataFrame({"feature": [1, 2]}),
            target=pd.Series([0, 1], index=[1, 0]),
            metadata={},
        )

        with self.assertRaisesRegex(ValueError, "indices must match"):
            split_dataset(dataset)
