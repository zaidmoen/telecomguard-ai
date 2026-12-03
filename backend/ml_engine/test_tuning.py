import json
from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from ml_engine.cross_validation import (
    ALGORITHMS,
    build_pipeline,
    cross_validate_model,
)
from ml_engine.data_loader import load_dataset
from ml_engine.splitting import split_dataset
from ml_engine.tuning import (
    MODEL_PREFIX,
    SEARCH_SPACES,
    _add_prefix,
    tune_algorithms,
    tune_model,
)

TREE_SPACE = {"max_depth": [2, 4, None], "min_samples_leaf": [1, 10]}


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
    """Remembers how many rows each fit() saw, to prove tuning never fits on all rows."""

    fit_sizes = []

    def fit(self, X, y=None):
        RecordingScaler.fit_sizes.append(len(X))
        return self

    def transform(self, X):
        return X[["tenure"]]


class TuningTests(TestCase):
    def test_every_algorithm_has_a_valid_search_space(self):
        self.assertEqual(set(SEARCH_SPACES), set(ALGORITHMS))
        for algorithm, (search, space) in SEARCH_SPACES.items():
            with self.subTest(algorithm=algorithm):
                self.assertIn(search, ("grid", "random"))
                valid_names = build_pipeline(algorithm, ["tenure"], ["plan"]).get_params()
                parts = space if isinstance(space, list) else [space]
                for part in parts:
                    for name in _add_prefix(part):
                        self.assertIn(name, valid_names)

    def test_grid_search_returns_best_params_and_all_candidates(self):
        X, y = make_data()
        results = tune_algorithms(
            X, y, ["tenure"], ["plan"], ["decision_tree"],
            search_spaces={"decision_tree": ("grid", TREE_SPACE)},
        )
        result = results["decision_tree"]

        self.assertEqual(result.search_type, "grid")
        self.assertEqual(len(result.cv_results), 6)  # 3 x 2 combinations
        self.assertIn(result.best_params["max_depth"], TREE_SPACE["max_depth"])
        self.assertIn(result.best_params["min_samples_leaf"], TREE_SPACE["min_samples_leaf"])
        self.assertEqual(result.best_params, result.cv_results[0]["params"])

        # Best candidate is the one with the highest mean F1.
        best_f1 = max(row["f1_mean"] for row in result.cv_results)
        self.assertAlmostEqual(result.summary["f1_mean"], best_f1, places=9)
        self.assertEqual([row["rank"] for row in result.cv_results][0], 1)

        # The returned estimator is already fitted and can predict.
        predictions = result.best_estimator.predict(X)
        self.assertEqual(len(predictions), len(X))

    def test_best_score_matches_plain_cross_validation(self):
        X, y = make_data()
        result = tune_algorithms(
            X, y, ["tenure"], ["plan"], ["decision_tree"],
            search_spaces={"decision_tree": ("grid", TREE_SPACE)},
        )["decision_tree"]

        pipeline = build_pipeline("decision_tree", ["tenure"], ["plan"])
        pipeline.set_params(**{MODEL_PREFIX + name: value for name, value in result.best_params.items()})
        cv_scores = cross_validate_model(pipeline, X, y)

        # Same 5 folds, same seed -> tuning and TG-07 CV agree exactly.
        self.assertAlmostEqual(result.summary["f1_mean"], cv_scores["f1_mean"], places=9)
        self.assertAlmostEqual(result.summary["accuracy_mean"], cv_scores["accuracy_mean"], places=9)

    def test_random_search_tries_n_iter_candidates_and_is_reproducible(self):
        X, y = make_data()
        pipeline = build_pipeline("decision_tree", ["tenure"], ["plan"])
        space = _add_prefix({"max_depth": [2, 3, 4, 5, 6, 8, None], "min_samples_leaf": [1, 2, 5, 10]})

        first = tune_model(pipeline, space, X, y, search="random", n_iter=4)
        second = tune_model(pipeline, space, X, y, search="random", n_iter=4)

        self.assertEqual(len(first.cv_results), 4)
        self.assertEqual(first.cv_results, second.cv_results)
        self.assertEqual(first.best_params, second.best_params)

    def test_results_can_be_stored_as_json(self):
        X, y = make_data()
        results = tune_algorithms(
            X, y, ["tenure"], ["plan"], ["naive_bayes", "svm"],
            search_spaces={
                "naive_bayes": ("grid", {"classifier__var_smoothing": [1e-9, 1e-3]}),
                "svm": ("grid", [{"kernel": ["rbf"], "C": [1], "gamma": ["scale", 0.01]}]),
            },
        )
        for result in results.values():
            text = json.dumps(result.to_dict())
            self.assertNotIn("best_estimator", text)
            self.assertEqual(json.loads(text)["best_params"], result.best_params)

    def test_preprocessing_is_fitted_only_on_training_folds(self):
        X, y = make_data(200)
        RecordingScaler.fit_sizes = []
        pipeline = make_pipeline(RecordingScaler(), DecisionTreeClassifier(random_state=42))
        space = {"decisiontreeclassifier__max_depth": [2, 3]}

        tune_model(pipeline, space, X, y)

        # 2 candidates x 5 folds on 160 rows each, then one final re-fit on the
        # whole 200-row training split. Nothing is ever fitted on extra data.
        self.assertEqual(sorted(RecordingScaler.fit_sizes), [160] * 10 + [200])

    def test_rejects_unknown_search_type_algorithm_and_bad_data(self):
        X, y = make_data()
        pipeline = build_pipeline("decision_tree", ["tenure"], ["plan"])
        with self.assertRaisesRegex(ValueError, "Unsupported search type"):
            tune_model(pipeline, {}, X, y, search="bayes")
        with self.assertRaisesRegex(ValueError, "No search space"):
            tune_algorithms(X, y, ["tenure"], ["plan"], ["unknown"])
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            tune_algorithms(X, y.iloc[:-1], ["tenure"], ["plan"], ["decision_tree"])

    def test_telco_decision_tree_tuning_on_the_training_split(self):
        dataset = load_dataset("curated/telco_churn.csv", "Churn")
        X_train, X_test, y_train, _ = split_dataset(dataset)

        result = tune_algorithms(
            X_train, y_train,
            dataset.metadata["numeric_features"],
            dataset.metadata["categorical_features"],
            ["decision_tree"],
        )["decision_tree"]

        self.assertEqual(len(result.cv_results), 40)  # 2 x 5 x 4 grid
        self.assertGreater(result.summary["f1_mean"], 0.5)
        self.assertEqual(len(result.best_estimator.predict(X_test)), len(X_test))
