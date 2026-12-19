"""Train, threshold, evaluate and cache the five classifiers.

Protocol (unchanged from the original pipeline):
  stratified 70/30 split (seed 42) -> stratified 5-fold CV search on the 70%,
  refit on F1 -> one evaluation on the untouched 30% test split.
Optimization (see docs/ml-optimization/README.md):
  wider search spaces, class weighting as a searchable option, stateless
  feature engineering, and a decision threshold chosen from out-of-fold
  training predictions. The threshold procedure is scored with nested CV so the
  reported CV F1 (used for model selection) is not optimistically biased.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, RandomizedSearchCV

from ml_engine.evaluation import evaluate_model
from ml_engine.pipelines import build_pipeline
from ml_engine.search_spaces import optimized_search
from ml_engine.splitting import split_dataset
from ml_engine.thresholds import (
    DEFAULT_THRESHOLD, RANDOM_STATE, build_cv, nested_threshold_cv, select_threshold, threshold_curve,
)

# Retained per classifier: a technique is kept only when it raised nested CV F1
# over "wider search + OOF threshold" and won in at least 4 of the 5 paired folds
# (docs/ml-optimization/README.md). SMOTE never met the rule, so it is not used.
OPTIMIZATION = {
    "naive_bayes": {"feature_engineering": True, "class_weighting": False, "sampler": None},
    "decision_tree": {"feature_engineering": True, "class_weighting": False, "sampler": None},
    "random_forest": {"feature_engineering": True, "class_weighting": False, "sampler": None},
    "xgboost": {"feature_engineering": False, "class_weighting": True, "sampler": None},
    "svm": {"feature_engineering": False, "class_weighting": False, "sampler": None},
}
PIPELINE_VERSION = "v3"
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}
# Parallel workers for the hyperparameter search (results do not depend on it).
N_JOBS = int(os.environ.get("ML_N_JOBS", "-1"))
ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("MODEL_ARTIFACT_DIR", str(ROOT / "artifacts")))


def _cache_key(algorithm):
    fingerprint = hashlib.sha256((ROOT / "data/curated/telco_churn.csv").read_bytes()).hexdigest()[:16]
    config = json.dumps(OPTIMIZATION[algorithm], sort_keys=True)
    raw = f"{PIPELINE_VERSION}:{config}:{fingerprint}:{sklearn.__version__}:{xgboost.__version__}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _search(algorithm, pipeline):
    kind, space, n_iter = optimized_search(algorithm, OPTIMIZATION[algorithm]["class_weighting"])
    common = dict(scoring=SCORING, refit="f1", cv=build_cv(), n_jobs=N_JOBS, error_score="raise")
    if kind == "grid":
        return GridSearchCV(pipeline, space, **common)
    return RandomizedSearchCV(pipeline, space, n_iter=n_iter, random_state=RANDOM_STATE, **common)


def _plain(value):
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.item() if hasattr(value, "item") else value


def _means(summary):
    return {metric: values["mean"] for metric, values in summary.items()}


def train(data, algorithm):
    split = split_dataset(data)
    X_train, y_train = split.X_train, split.y_train
    config = OPTIMIZATION[algorithm]
    pipeline = build_pipeline(algorithm, data, config["feature_engineering"], config["sampler"])
    search = _search(algorithm, pipeline).fit(X_train, y_train)

    # Threshold: nested CV for an honest score, outer OOF probabilities for the final value.
    nested = nested_threshold_cv(clone(search.best_estimator_), X_train, y_train)
    oof = nested["oof_probabilities"]
    threshold = select_threshold(y_train.to_numpy(), oof)
    model = FixedThresholdClassifier(search.best_estimator_, threshold=threshold).fit(X_train, y_train)

    tuned, default = nested["tuned"], nested["default"]
    metrics = evaluate_model(model, split.X_test, split.y_test)
    default_test = evaluate_model(search.best_estimator_, split.X_test, split.y_test)
    importance = permutation_importance(model, X_train, y_train, scoring="f1", n_repeats=3,
                                        random_state=RANDOM_STATE, n_jobs=1)
    metrics.update({
        "threshold": threshold,
        "threshold_method": "Maximises churn F1 on out-of-fold predictions from stratified 5-fold CV of the training split",
        "fold_thresholds": nested["fold_thresholds"],
        "threshold_curve": threshold_curve(y_train.to_numpy(), oof, np.round(np.arange(0.05, 0.951, 0.05), 2)),
        # CV statistics of the full procedure (model + threshold), from nested CV.
        "cv_mean": tuned["f1"]["mean"], "cv_f1": tuned["f1"]["folds"], "cv_f1_std": tuned["f1"]["std"],
        "cv_accuracy": tuned["accuracy"]["folds"], "cv_accuracy_mean": tuned["accuracy"]["mean"],
        "cv_accuracy_std": tuned["accuracy"]["std"], "cv_precision_mean": tuned["precision"]["mean"],
        "cv_recall_mean": tuned["recall"]["mean"], "cv_roc_auc_mean": tuned["roc_auc"]["mean"],
        "default_threshold": {
            "threshold": DEFAULT_THRESHOLD, "cv": _means(default),
            "test": {key: default_test[key] for key in ("accuracy", "precision", "recall", "f1")},
        },
        "search_cv_f1": float(search.best_score_),
        "best_params": {name: _plain(value) for name, value in search.best_params_.items()},
        "optimization": {**config, "threshold": "out-of-fold F1"},
        "feature_importance": sorted(
            [{"feature": name, "importance": float(value)}
             for name, value in zip(X_train.columns, importance.importances_mean)],
            key=lambda item: item["importance"], reverse=True),
    })
    return {"pipeline": model, "metrics": metrics}


def load_or_train(data, algorithm):
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / f"{algorithm}-{_cache_key(algorithm)}.joblib"
    if path.exists():
        return joblib.load(path)
    if os.environ.get("ML_ALLOW_RUNTIME_TRAINING", "true").lower() == "false":
        raise RuntimeError(f"Missing prebuilt model artifact for {algorithm}")
    result = train(data, algorithm)
    fd, tmp = tempfile.mkstemp(dir=STORE)
    os.close(fd)
    try:
        joblib.dump(result, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return result
