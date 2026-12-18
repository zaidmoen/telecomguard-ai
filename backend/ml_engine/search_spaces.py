"""Hyperparameter search spaces for the five classifiers.

BASELINE_GRIDS are the original small grids (kept so the baseline stays
reproducible). `optimized_search` returns the wider spaces used after the
performance audit. With `class_weighting=True` each space also lets the search
decide whether to up-weight the churn class; "no weighting" is always one of
the candidates, so weighting is only kept when cross-validation F1 prefers it.
"""
from scipy.stats import loguniform, randint, uniform

BASELINE_GRIDS = {
    "naive_bayes": {"model__classifier__var_smoothing": [1e-9, 1e-7]},
    "decision_tree": {"model__max_depth": [4, 8, None]},
    "random_forest": {"model__max_depth": [8, None], "model__n_estimators": [100]},
    "xgboost": {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]},
    "svm": {"model__estimator__C": [0.5, 2], "model__estimator__gamma": ["scale"]},
}

# Ratio of non-churn to churn customers in the training split (3,622 / 1,308).
CHURN_RATIO = 2.77

# Randomized search budgets. Grid search is used for Naive Bayes (small space).
N_ITER = {"decision_tree": 60, "random_forest": 30, "xgboost": 60, "svm": 12}


def _weights(algorithm: str) -> dict:
    """Class-weighting candidates; the first value of each list means 'off'."""
    return {
        "naive_bayes": {"model__classifier__priors": [None, [0.5, 0.5]]},
        "decision_tree": {"model__class_weight": [None, "balanced"]},
        "random_forest": {"model__class_weight": [None, "balanced", "balanced_subsample"]},
        "xgboost": {"model__scale_pos_weight": [1.0, 1.5, 2.0, 2.5, CHURN_RATIO]},
        "svm": {"model__estimator__class_weight": [None, "balanced"]},
    }[algorithm]


def _space(algorithm: str) -> dict:
    return {
        "naive_bayes": {
            "model__classifier__var_smoothing": [10.0 ** -i for i in range(9, -1, -1)] + [3.0, 10.0],
        },
        "decision_tree": {
            "model__criterion": ["gini", "entropy", "log_loss"],
            "model__max_depth": [3, 4, 5, 6, 7, 8, 10, 12, None],
            "model__min_samples_leaf": [1, 5, 10, 20, 40, 80],
            "model__min_samples_split": [2, 10, 20, 50],
            "model__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3, 3e-3],
        },
        "random_forest": {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [6, 8, 10, 12, 16, None],
            "model__min_samples_leaf": [1, 2, 4, 8, 16],
            "model__max_features": ["sqrt", "log2", 0.3, 0.5],
        },
        "xgboost": {
            "model__n_estimators": randint(100, 601),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__max_depth": [2, 3, 4, 5, 6],
            "model__min_child_weight": [1, 3, 5, 10],
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__gamma": [0.0, 0.5, 1.0, 2.0],
            "model__reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
        },
        "svm": {
            "model__estimator__kernel": ["rbf"],
            "model__estimator__C": loguniform(0.05, 20),
            "model__estimator__gamma": ["scale", 0.003, 0.01, 0.03, 0.1],
        },
    }[algorithm]


def optimized_search(algorithm: str, class_weighting: bool = True):
    """Return (search type, parameter space, n_iter) for one classifier."""
    space = dict(_space(algorithm))
    if class_weighting:
        space.update(_weights(algorithm))
    if algorithm == "naive_bayes":
        return "grid", space, None
    return "random", space, N_ITER[algorithm]
