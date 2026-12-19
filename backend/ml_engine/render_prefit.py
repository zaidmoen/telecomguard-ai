"""Build deployment artifacts from the already selected training-CV configurations.

Refit on the original 70% training partition, preserve the recorded CV statistics
and threshold, evaluate the actual fitted model on the held-out partition, and
save the same artifact format as model_store. No hyperparameter search at deploy.
"""
import json

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.inspection import permutation_importance
from sklearn.model_selection import FixedThresholdClassifier

from ml_engine.evaluation import evaluate_model
from ml_engine.experiments import RESULTS_DIR
from ml_engine.model_store import OPTIMIZATION, STORE, _cache_key
from ml_engine.pipelines import build_pipeline
from ml_engine.prediction_service import dataset
from ml_engine.splitting import split_dataset
from ml_engine.thresholds import (
    DEFAULT_THRESHOLD, RANDOM_STATE, oof_probabilities, threshold_curve,
)


def main():
    data = dataset()
    split = split_dataset(data)
    X, y = split.X_train, split.y_train
    selection = json.loads((RESULTS_DIR / "final-selection.json").read_text())
    STORE.mkdir(parents=True, exist_ok=True)

    for algorithm, config in OPTIMIZATION.items():
        name = selection["models"][algorithm]["config"]
        report = json.loads((RESULTS_DIR / f"cv-{name}.json").read_text())
        if any(report[key] != value for key, value in config.items()):
            raise RuntimeError(f"Saved configuration does not match {algorithm}")
        versions = report["environment"]
        if (versions["scikit_learn"], versions["xgboost"], versions["numpy"]) != (
            sklearn.__version__, xgboost.__version__, np.__version__
        ):
            raise RuntimeError("Deployment ML versions differ from recorded CV versions")

        entry = report["models"][algorithm]
        pipeline = build_pipeline(
            algorithm, data, config["feature_engineering"], config["sampler"]
        ).set_params(**entry["best_params"])
        threshold = entry["deployment_threshold"]
        oof = oof_probabilities(pipeline, X, y)
        pipeline.fit(X, y)
        model = FixedThresholdClassifier(pipeline, threshold=threshold).fit(X, y)
        metrics = evaluate_model(model, split.X_test, split.y_test)
        default_test = evaluate_model(pipeline, split.X_test, split.y_test)
        tuned = entry["nested_cv_tuned_threshold"]
        default = entry["nested_cv_default_threshold"]
        importance = permutation_importance(
            model, X, y, scoring="f1", n_repeats=3, random_state=RANDOM_STATE, n_jobs=1
        )
        metrics.update({
            "threshold": threshold,
            "threshold_method": "Maximises churn F1 on out-of-fold predictions from stratified 5-fold CV of the training split",
            "fold_thresholds": entry["fold_thresholds"],
            "threshold_curve": threshold_curve(y.to_numpy(), oof, np.round(np.arange(0.05, 0.951, 0.05), 2)),
            "cv_mean": tuned["f1"]["mean"],
            "cv_f1": tuned["f1"]["folds"],
            "cv_f1_std": tuned["f1"]["std"],
            "cv_accuracy": tuned["accuracy"]["folds"],
            "cv_accuracy_mean": tuned["accuracy"]["mean"],
            "cv_accuracy_std": tuned["accuracy"]["std"],
            "cv_precision_mean": tuned["precision"]["mean"],
            "cv_recall_mean": tuned["recall"]["mean"],
            "cv_roc_auc_mean": tuned["roc_auc"]["mean"],
            "default_threshold": {
                "threshold": DEFAULT_THRESHOLD,
                "cv": {metric: values["mean"] for metric, values in default.items()},
                "test": {key: default_test[key] for key in ("accuracy", "precision", "recall", "f1")},
            },
            "search_cv_f1": entry["search_cv_at_0_5"]["f1"]["mean"],
            "best_params": entry["best_params"],
            "optimization": {**config, "threshold": "out-of-fold F1"},
            "feature_importance": sorted(
                [{"feature": feature, "importance": float(value)}
                 for feature, value in zip(X.columns, importance.importances_mean)],
                key=lambda item: item["importance"], reverse=True
            ),
        })
        path = STORE / f"{algorithm}-{_cache_key(algorithm)}.joblib"
        joblib.dump({"pipeline": model, "metrics": metrics}, path)
        # Verify serialized artifacts can be restored and used before deployment.
        restored = joblib.load(path)
        if not np.array_equal(model.predict(split.X_test.iloc[:5]),
                              restored["pipeline"].predict(split.X_test.iloc[:5])):
            raise RuntimeError(f"Artifact reload failed: {algorithm}")
        print(f"Ready: {algorithm} | test F1={metrics['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
