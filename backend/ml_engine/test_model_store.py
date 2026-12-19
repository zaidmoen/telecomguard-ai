from unittest import TestCase, mock

import numpy as np

from ml_engine import model_store
from ml_engine.data_loader import load_dataset
from ml_engine.splitting import split_dataset

TINY_SPACE = ("grid", {"model__max_depth": [4, 6]}, None)


class ModelStoreTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset("curated/telco_churn.csv", "Churn")
        with mock.patch.object(model_store, "optimized_search", return_value=TINY_SPACE):
            cls.result = model_store.train(cls.data, "decision_tree")

    def test_prediction_uses_the_selected_threshold(self):
        model, metrics = self.result["pipeline"], self.result["metrics"]
        X_test = split_dataset(self.data).X_test
        proba = model.predict_proba(X_test)[:, 1]
        np.testing.assert_array_equal(model.predict(X_test), (proba >= metrics["threshold"]).astype(int))

    def test_threshold_comes_from_training_folds_only(self):
        metrics = self.result["metrics"]
        self.assertEqual(len(metrics["fold_thresholds"]), 5)
        self.assertEqual(len(metrics["cv_f1"]), 5)
        self.assertTrue(0 < metrics["threshold"] < 1)
        self.assertAlmostEqual(metrics["cv_mean"], float(np.mean(metrics["cv_f1"])))

    def test_reports_default_threshold_comparison_and_curve(self):
        metrics = self.result["metrics"]
        self.assertEqual(metrics["default_threshold"]["threshold"], 0.5)
        for scope in ("cv", "test"):
            self.assertTrue({"accuracy", "precision", "recall", "f1"} <= set(metrics["default_threshold"][scope]))
        self.assertTrue(all({"threshold", "precision", "recall", "f1"} <= set(p) for p in metrics["threshold_curve"]))
        self.assertIn(metrics["best_params"]["model__max_depth"], (4, 6))
