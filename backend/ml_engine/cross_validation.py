"""TG-07: stratified 5-fold cross-validation on the training set only."""
from typing import Iterable

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from ml_engine.models import build_model
from ml_engine.preprocessing import build_preprocessor

N_SPLITS = 5
RANDOM_STATE = 42

# The five required classifiers (keys understood by models.build_model).
ALGORITHMS = ("naive_bayes", "decision_tree", "random_forest", "xgboost", "svm")

# Metrics we report. F1 is computed for the positive class (1 = churn).
SCORING = {"accuracy": "accuracy", "f1": "f1"}


def build_cv() -> StratifiedKFold:
    """Five folds that keep the class balance, shuffled with a fixed seed."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def build_pipeline(algorithm: str, numeric_features: list, categorical_features: list) -> Pipeline:
    """Fresh preprocessing + classifier in one pipeline, shared by CV and tuning."""
    return Pipeline([
        ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
        ("model", build_model(algorithm)),
    ])


def check_training_data(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Make sure the training data can be split into stratified folds."""
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of rows.")
    if y_train.value_counts().min() < N_SPLITS:
        raise ValueError(f"Each class needs at least {N_SPLITS} samples for {N_SPLITS}-fold CV.")


def cross_validate_model(estimator: BaseEstimator, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Run 5-fold CV for one estimator and summarise accuracy and F1.

    Pass a full Pipeline (preprocessor + classifier). scikit-learn then re-fits
    the whole pipeline on each set of 4 training folds and scores the 5th fold,
    so preprocessing never sees the validation fold (no leakage).
    """
    check_training_data(X_train, y_train)

    # error_score="raise": a crashing fold must fail loudly, not become a silent NaN.
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=build_cv(),
        scoring=SCORING,
        n_jobs=1,
        error_score="raise",
    )

    result = {}
    for metric in SCORING:
        fold_scores = scores[f"test_{metric}"]
        result[f"{metric}_mean"] = float(fold_scores.mean())
        result[f"{metric}_std"] = float(fold_scores.std())
        result[f"{metric}_folds"] = [float(score) for score in fold_scores]
    return result


def cross_validate_algorithms(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list,
    categorical_features: list,
    algorithms: Iterable[str] = ALGORITHMS,
) -> dict:
    """Cross-validate each algorithm with its own fresh preprocessing + model pipeline.

    Returns {algorithm: {accuracy_mean, accuracy_std, accuracy_folds, f1_mean, ...}}.
    Use only the 70% training split here; the 30% test set stays untouched.
    """
    results = {}
    for algorithm in algorithms:
        pipeline = build_pipeline(algorithm, numeric_features, categorical_features)
        results[algorithm] = cross_validate_model(pipeline, X_train, y_train)
    return results
