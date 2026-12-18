from unittest import TestCase

import numpy as np
import pandas as pd

from ml_engine.data_loader import load_dataset
from ml_engine.features import TelcoFeatureEngineer
from ml_engine.pipelines import build_pipeline
from ml_engine.splitting import split_dataset

ALGORITHMS = ("naive_bayes", "decision_tree", "random_forest", "xgboost", "svm")


class FeatureEngineeringTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset("curated/telco_churn.csv", "Churn")

    def test_blank_total_charges_become_zero_only_for_new_customers(self):
        X = self.data.features
        out = TelcoFeatureEngineer().fit(X).transform(X)
        new = X["tenure"] == 0
        self.assertEqual(int(X["TotalCharges"].isna().sum()), 11)
        self.assertTrue((out.loc[new, "TotalCharges"] == 0).all())
        self.assertEqual(int(out["TotalCharges"].isna().sum()), 0)
        pd.testing.assert_series_equal(out.loc[~new, "TotalCharges"], X.loc[~new, "TotalCharges"])

    def test_derived_columns(self):
        row = self.data.features.iloc[[0]].copy()
        row[["tenure", "MonthlyCharges", "TotalCharges"]] = [10, 80.0, 700.0]
        row["PaymentMethod"] = "Credit card (automatic)"
        out = TelcoFeatureEngineer().fit(row).transform(row).iloc[0]
        self.assertAlmostEqual(out["AvgMonthlyCharges"], 70.0)
        self.assertAlmostEqual(out["ChargeDelta"], 10.0)
        self.assertEqual(out["AutoPayment"], "Yes")
        self.assertNotIn("No internet service", set(TelcoFeatureEngineer().fit_transform(self.data.features)["OnlineSecurity"]))

    def test_transform_is_stateless(self):
        X = self.data.features
        first = TelcoFeatureEngineer().fit(X.iloc[:100]).transform(X.iloc[500:600])
        second = TelcoFeatureEngineer().fit(X.iloc[1000:]).transform(X.iloc[500:600])
        pd.testing.assert_frame_equal(first, second)

    def test_every_classifier_trains_and_predicts_with_engineered_features(self):
        split = split_dataset(self.data)
        X, y = split.X_train.iloc[:400], split.y_train.iloc[:400]
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                pipeline = build_pipeline(algorithm, self.data, feature_engineering=True).fit(X, y)
                proba = pipeline.predict_proba(split.X_test.iloc[:50])[:, 1]
                self.assertEqual(proba.shape, (50,))
                self.assertTrue(np.all((proba >= 0) & (proba <= 1)))


try:
    import imblearn  # noqa: F401
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False


class ResamplingTests(TestCase):
    def test_smote_only_resamples_training_data(self):
        if not HAS_IMBLEARN:
            self.skipTest("imbalanced-learn not installed (dev dependency)")
        data = load_dataset("curated/telco_churn.csv", "Churn")
        split = split_dataset(data)
        X, y = split.X_train.iloc[:600], split.y_train.iloc[:600]
        pipeline = build_pipeline("decision_tree", data, feature_engineering=True, sampler="smote").fit(X, y)
        processed = pipeline[:-2].transform(X)  # features + preprocess, sampler skipped
        resampled_X, resampled_y = pipeline.named_steps["sampler"].fit_resample(processed, y)
        self.assertEqual(int(resampled_y.sum()), int((resampled_y == 0).sum()))
        self.assertGreater(len(resampled_y), len(y))
        self.assertEqual(len(pipeline.predict(split.X_test)), len(split.X_test))
