from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from ml_engine.thresholds import (
    THRESHOLD_GRID, classification_scores, nested_threshold_cv, oof_probabilities,
    select_threshold, threshold_curve,
)


class Memorizer(BaseEstimator, ClassifierMixin):
    """Predicts churn = 1 only for rows it was trained on, exposing any leakage."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.seen_ = set(X["row_id"])
        return self

    def predict_proba(self, X):
        hit = X["row_id"].isin(self.seen_).to_numpy(dtype=float)
        return np.column_stack([1 - hit, hit])


def make_data(rows=200):
    rng = np.random.RandomState(0)
    y = pd.Series(([0] * 3 + [1]) * (rows // 4))
    X = pd.DataFrame({"row_id": range(rows), "signal": rng.normal(size=rows) + 1.5 * y})
    return X, y


class ThresholdTests(TestCase):
    def test_oof_rows_are_never_scored_by_a_model_that_saw_them(self):
        X, y = make_data()
        self.assertTrue(np.all(oof_probabilities(Memorizer(), X, y) == 0))

    def test_nested_cv_never_uses_validation_rows_for_fitting_or_thresholds(self):
        X, y = make_data()
        result = nested_threshold_cv(Memorizer(), X, y)
        self.assertTrue(np.all(result["oof_probabilities"] == 0))
        self.assertEqual(len(result["fold_thresholds"]), 5)
        self.assertEqual(len(result["tuned"]["f1"]["folds"]), 5)

    def test_selected_threshold_maximises_f1_on_the_curve(self):
        X, y = make_data()
        proba = oof_probabilities(LogisticRegression(), X[["signal"]], y)
        threshold = select_threshold(y, proba)
        best = max(row["f1"] for row in threshold_curve(y, proba))
        self.assertAlmostEqual(classification_scores(y, proba, threshold)["f1"], best, places=12)
        self.assertIn(threshold, THRESHOLD_GRID)

    def test_tuned_threshold_is_not_worse_than_default_on_training_oof(self):
        X, y = make_data(400)
        proba = oof_probabilities(LogisticRegression(), X[["signal"]], y)
        tuned = classification_scores(y, proba, select_threshold(y, proba))["f1"]
        self.assertGreaterEqual(tuned, classification_scores(y, proba, 0.5)["f1"])

    def test_ties_prefer_the_threshold_closest_to_one_half(self):
        y = np.array([0, 0, 1, 1])
        proba = np.array([0.1, 0.2, 0.8, 0.9])  # every threshold in (0.2, 0.8] is perfect
        self.assertEqual(select_threshold(y, proba), 0.5)
