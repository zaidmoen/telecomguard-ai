from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from ml_engine.cross_validation import (
    ALGORITHMS,
    N_SPLITS,
    build_cv,
    cross_validate_algorithms,
    cross_validate_model,
)
from ml_engine.data_loader import load_dataset
from ml_engine.splitting import split_dataset

METRICS = ("accuracy", "f1")


def make_data(rows=200):
    """Small synthetic churn-like data: one numeric and one categorical feature."""
    rng = np.random.RandomState(0)
    target = pd.Series(([0] * 3 + [1] * 1) * (rows // 4))
    features = pd.DataFrame({
        "tenure": rng.randint(1, 72, size=rows) - 20 * target.to_numpy(),
        "plan": rng.choice(["basic", "plus", "pro"], size=rows),
    })
    return features, target


class RecordingScaler(BaseEstimator, TransformerMixin):
    """Remembers how many rows each fit() saw, to prove fitting happens per fold."""

    fit_sizes = []

    def fit(self, X, y=None):
        RecordingScaler.fit_sizes.append(len(X))
        return self

    def transform(self, X):
        return X[["tenure"]]


class CrossValidationTests(TestCase):
    def test_cv_is_stratified_five_fold_with_fixed_seed(self):
        cv = build_cv()
        self.assertIsInstance(cv, StratifiedKFold)
        self.assertEqual(cv.get_n_splits(), 5)
        self.assertTrue(cv.shuffle)
        self.assertEqual(cv.random_state, 42)

    def test_returns_mean_std_and_five_folds_for_every_algorithm(self):
        X, y = make_data()
        results = cross_validate_algorithms(X, y, ["tenure"], ["plan"])

        self.assertEqual(set(results), set(ALGORITHMS))
        for algorithm, result in results.items():
            for metric in METRICS:
                with self.subTest(algorithm=algorithm, metric=metric):
                    self.assertEqual(len(result[f"{metric}_folds"]), N_SPLITS)
                    self.assertTrue(0.0 <= result[f"{metric}_mean"] <= 1.0)
                    self.assertGreaterEqual(result[f"{metric}_std"], 0.0)
                    self.assertAlmostEqual(
                        result[f"{metric}_mean"], np.mean(result[f"{metric}_folds"]), places=9
                    )

    def test_results_are_reproducible(self):
        X, y = make_data()
        first = cross_validate_algorithms(X, y, ["tenure"], ["plan"], ["decision_tree"])
        second = cross_validate_algorithms(X, y, ["tenure"], ["plan"], ["decision_tree"])
        self.assertEqual(first, second)

    def test_preprocessing_is_fitted_only_on_training_folds(self):
        X, y = make_data(200)
        RecordingScaler.fit_sizes = []
        pipeline = make_pipeline(RecordingScaler(), DecisionTreeClassifier(random_state=42))

        cross_validate_model(pipeline, X, y)

        # 5 folds -> 5 fits, each on 4/5 of the rows (160 of 200), never on all 200.
        self.assertEqual(RecordingScaler.fit_sizes, [160] * N_SPLITS)

    def test_rejects_classes_too_small_for_five_folds(self):
        X, y = make_data(40)
        y = pd.Series([0] * 38 + [1] * 2)
        with self.assertRaisesRegex(ValueError, "at least 5 samples"):
            cross_validate_algorithms(X, y, ["tenure"], ["plan"], ["decision_tree"])

    def test_rejects_mismatched_lengths(self):
        X, y = make_data()
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            cross_validate_algorithms(X, y.iloc[:-1], ["tenure"], ["plan"], ["decision_tree"])

    def test_telco_training_split_gives_sensible_scores(self):
        dataset = load_dataset("curated/telco_churn.csv", "Churn")
        X_train, _, y_train, _ = split_dataset(dataset)

        results = cross_validate_algorithms(
            X_train,
            y_train,
            dataset.metadata["numeric_features"],
            dataset.metadata["categorical_features"],
            ["decision_tree"],
        )

        result = results["decision_tree"]
        self.assertEqual(len(result["accuracy_folds"]), N_SPLITS)
        self.assertGreater(result["accuracy_mean"], 0.6)
        self.assertGreater(result["f1_mean"], 0.3)
