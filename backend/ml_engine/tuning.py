"""TG-08: hyperparameter tuning on the training set only (GridSearchCV / RandomizedSearchCV)."""
from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from ml_engine.cross_validation import (
    ALGORITHMS,
    RANDOM_STATE,
    SCORING,
    build_cv,
    build_pipeline,
    check_training_data,
)

# The best candidate is chosen by F1 (the churn class is only ~26% of the data,
# so accuracy alone would reward always predicting "no churn").
REFIT_METRIC = "f1"

# Candidates tried by RandomizedSearchCV (the big search spaces).
N_ITER = 20

# Pipeline step that holds the classifier (see cross_validation.build_pipeline).
MODEL_PREFIX = "model__"

# Search space per algorithm: (search type, parameters).
#   "grid"   -> try every combination (small spaces)
#   "random" -> try N_ITER random combinations (big spaces, keeps training time low)
# Names are the classifier's own parameter names; the pipeline prefix is added for us.
SEARCH_SPACES = {
    "naive_bayes": ("grid", {
        "classifier__var_smoothing": [10.0 ** -i for i in range(9, -3, -1)],
    }),
    "decision_tree": ("grid", {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_leaf": [1, 5, 10, 20],
    }),
    "random_forest": ("random", {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 15],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", "log2"],
    }),
    "xgboost": ("random", {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }),
    "svm": ("grid", [
        {"kernel": ["rbf"], "C": [0.1, 1, 10], "gamma": ["scale", "auto", 0.01]},
        {"kernel": ["linear"], "C": [0.1, 1]},
    ]),
}


@dataclass
class TuningResult:
    algorithm: str
    search_type: str
    best_params: dict
    best_estimator: BaseEstimator  # best pipeline, re-fitted on the whole training split
    summary: dict                  # CV mean/std of accuracy and F1 for the best candidate
    cv_results: list               # every candidate tried, best first

    def to_dict(self) -> dict:
        """JSON-friendly view (the fitted estimator is left out; save it with joblib)."""
        return {
            "algorithm": self.algorithm,
            "search_type": self.search_type,
            "best_params": self.best_params,
            "summary": self.summary,
            "cv_results": self.cv_results,
        }


def _plain(value):
    """Turn numpy numbers into normal Python numbers so results can be stored as JSON."""
    return value.item() if hasattr(value, "item") else value


def _add_prefix(space):
    """Point the parameter names at the classifier step of the pipeline."""
    if isinstance(space, list):
        return [_add_prefix(part) for part in space]
    return {MODEL_PREFIX + name: values for name, values in space.items()}


def _clean_params(params: dict) -> dict:
    return {
        (name[len(MODEL_PREFIX):] if name.startswith(MODEL_PREFIX) else name): _plain(value)
        for name, value in params.items()
    }


def tune_model(
    pipeline: BaseEstimator,
    param_space,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    search: str = "grid",
    n_iter: int = N_ITER,
    algorithm: str = "model",
) -> TuningResult:
    """Search the best parameters of one pipeline with the same 5-fold CV as TG-07.

    param_space uses full pipeline names (e.g. "model__max_depth"). Every candidate
    is scored on validation folds cut from the training split, and preprocessing is
    re-fitted inside each fold, so the 30% test set is never touched.
    """
    check_training_data(X_train, y_train)

    common = dict(
        scoring=SCORING,
        refit=REFIT_METRIC,
        cv=build_cv(),
        n_jobs=1,
        error_score="raise",  # a crashing candidate must fail loudly, not become NaN
    )
    if search == "grid":
        searcher = GridSearchCV(pipeline, param_space, **common)
    elif search == "random":
        searcher = RandomizedSearchCV(
            pipeline, param_space, n_iter=n_iter, random_state=RANDOM_STATE, **common
        )
    else:
        raise ValueError(f"Unsupported search type: {search!r}")
    searcher.fit(X_train, y_train)

    results = searcher.cv_results_
    cv_results = [
        {
            "rank": int(results[f"rank_test_{REFIT_METRIC}"][i]),
            "params": _clean_params(results["params"][i]),
            "f1_mean": float(results["mean_test_f1"][i]),
            "f1_std": float(results["std_test_f1"][i]),
            "accuracy_mean": float(results["mean_test_accuracy"][i]),
            "accuracy_std": float(results["std_test_accuracy"][i]),
        }
        for i in range(len(results["params"]))
    ]
    cv_results.sort(key=lambda row: row["rank"])

    best = searcher.best_index_
    summary = {
        "f1_mean": float(results["mean_test_f1"][best]),
        "f1_std": float(results["std_test_f1"][best]),
        "accuracy_mean": float(results["mean_test_accuracy"][best]),
        "accuracy_std": float(results["std_test_accuracy"][best]),
    }
    return TuningResult(
        algorithm=algorithm,
        search_type=search,
        best_params=_clean_params(searcher.best_params_),
        best_estimator=searcher.best_estimator_,
        summary=summary,
        cv_results=cv_results,
    )


def tune_algorithms(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list,
    categorical_features: list,
    algorithms: Iterable[str] = ALGORITHMS,
    search_spaces: Optional[dict] = None,
) -> dict:
    """Tune each algorithm and return {algorithm: TuningResult}.

    Use only the 70% training split here. search_spaces can override SEARCH_SPACES
    (handy for quick tests); it uses the same (search type, parameters) format.
    """
    spaces = SEARCH_SPACES if search_spaces is None else search_spaces
    results = {}
    for algorithm in algorithms:
        if algorithm not in spaces:
            raise ValueError(f"No search space defined for algorithm: {algorithm!r}")
        search, space = spaces[algorithm]
        pipeline = build_pipeline(algorithm, numeric_features, categorical_features)
        results[algorithm] = tune_model(
            pipeline, _add_prefix(space), X_train, y_train, search=search, algorithm=algorithm
        )
    return results
