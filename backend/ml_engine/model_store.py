import hashlib
import os
import tempfile
from pathlib import Path
import joblib
import numpy as np
from sklearn.inspection import permutation_importance
import sklearn
import xgboost
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from ml_engine.models import build_model
from ml_engine.preprocessing import build_preprocessor
from ml_engine.splitting import split_dataset
from ml_engine.evaluation import evaluate_model

GRIDS = {
    "naive_bayes": {"model__classifier__var_smoothing": [1e-9, 1e-7]},
    "decision_tree": {"model__max_depth": [4, 8, None]},
    "random_forest": {"model__max_depth": [8, None], "model__n_estimators": [100]},
    "xgboost": {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]},
    "svm": {"model__estimator__C": [0.5, 2], "model__estimator__gamma": ["scale"]},
}
ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("MODEL_ARTIFACT_DIR", str(ROOT / "artifacts")))

def load_or_train(data, algorithm):
    fingerprint = hashlib.sha256((ROOT / "data/curated/telco_churn.csv").read_bytes()).hexdigest()[:16]
    key = hashlib.sha256(f"v2:{fingerprint}:{sklearn.__version__}:{xgboost.__version__}".encode()).hexdigest()[:20]
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / f"{algorithm}-{key}.joblib"
    if path.exists():
        return joblib.load(path)
    split = split_dataset(data)
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(data.metadata["numeric_features"], data.metadata["categorical_features"])),
        ("model", build_model(algorithm)),
    ])
    search = GridSearchCV(pipeline, GRIDS[algorithm], scoring={"f1": "f1", "accuracy": "accuracy"}, refit="f1", cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=1, error_score="raise")
    search.fit(split.X_train, split.y_train)
    idx = search.best_index_
    scores = [float(search.cv_results_[f"split{i}_test_f1"][idx]) for i in range(5)]
    result = {"pipeline": search.best_estimator_, "metrics": {**evaluate_model(search.best_estimator_, split.X_test, split.y_test), "cv_f1": scores, "best_params": search.best_params_, "cv_mean": float(search.best_score_)}}
    accuracy = [float(search.cv_results_[f"split{i}_test_accuracy"][idx]) for i in range(5)]
    importance = permutation_importance(search.best_estimator_, split.X_train, split.y_train, scoring="f1", n_repeats=3, random_state=42, n_jobs=1)
    result["metrics"].update({
        "cv_accuracy": accuracy, "cv_accuracy_mean": float(np.mean(accuracy)),
        "cv_accuracy_std": float(np.std(accuracy)), "cv_f1_std": float(np.std(scores)),
        "feature_importance": sorted(
            [{"feature": name, "importance": float(value)} for name, value in zip(split.X_train.columns, importance.importances_mean)],
            key=lambda item: item["importance"], reverse=True),
    })
    fd, tmp = tempfile.mkstemp(dir=STORE)
    os.close(fd)
    try:
        joblib.dump(result, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return result
