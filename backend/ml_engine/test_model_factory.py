from unittest import TestCase

import pandas as pd
from scipy.sparse import issparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .models import build_model
from .preprocessing import build_preprocessor


ALGORITHMS = {
    "naive_bayes": GaussianNB,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "svm": SVC,
}


class ModelFactoryTests(TestCase):
    def test_builds_fresh_unfitted_estimators(self):
        for algorithm, expected_type in ALGORITHMS.items():
            with self.subTest(algorithm=algorithm):
                model = build_model(algorithm)
                self.assertIsNot(model, build_model(algorithm))
                classifier = (
                    model.named_steps["classifier"] if algorithm == "naive_bayes"
                    else model.estimator if algorithm == "svm" else model
                )
                self.assertIsInstance(classifier, expected_type)
                self.assertFalse(hasattr(classifier, "classes_"))
                if algorithm != "naive_bayes":
                    self.assertEqual(classifier.get_params()["random_state"], 42)

    def test_unknown_algorithm_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "Unsupported classification algorithm"):
            build_model("unsupported")

    def test_all_models_accept_sparse_output_from_project_preprocessor(self):
        features = pd.DataFrame({
            "tenure": range(1, 13),
            "category": [f"group_{i}" for i in range(12)],
        })
        target = [0, 1] * 6
        preprocessor = build_preprocessor(["tenure"], ["category"])
        self.assertTrue(issparse(preprocessor.fit_transform(features)))

        unseen = pd.DataFrame({"tenure": [2, 9], "category": ["group_0", "new_group"]})
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                pipeline = make_pipeline(
                    build_preprocessor(["tenure"], ["category"]),
                    build_model(algorithm),
                )
                pipeline.fit(features, target)
                predictions = pipeline.predict(unseen)
                self.assertEqual(predictions.shape, (2,))
                self.assertTrue(set(predictions).issubset({0, 1}))
                probabilities = pipeline.predict_proba(unseen)
                self.assertEqual(probabilities.shape, (2, 2))
                for row in probabilities:
                    self.assertAlmostEqual(sum(row), 1.0, places=6)
