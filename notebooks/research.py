"""Shared research-only helpers; production logic stays in backend/ml_engine."""
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from ml_engine.data_loader import load_dataset
from ml_engine.splitting import split_dataset
from ml_engine.preprocessing import build_preprocessor
from ml_engine.models import build_model

ALGORITHMS = ("naive_bayes", "decision_tree", "random_forest", "xgboost", "svm")
SEED = 42
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}

def load_experiment():
    dataset = load_dataset("curated/telco_churn.csv", "Churn")
    return dataset, split_dataset(dataset)

def make_pipeline(dataset, algorithm):
    return Pipeline([
        ("preprocessor", build_preprocessor(dataset.metadata["numeric_features"],
                                            dataset.metadata["categorical_features"])),
        ("model", build_model(algorithm, random_state=SEED)),
    ])

def folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def baseline_cv(dataset, split):
    rows = []
    for algorithm in ALGORITHMS:
        result = cross_validate(make_pipeline(dataset, algorithm), split.X_train,
                                split.y_train, cv=folds(), scoring=SCORING,
                                error_score="raise", n_jobs=1)
        row = {"algorithm": algorithm}
        for metric in SCORING:
            row[f"cv_{metric}_mean"] = float(result[f"test_{metric}"].mean())
            row[f"cv_{metric}_std"] = float(result[f"test_{metric}"].std())
        rows.append(row)
    return sorted(rows, key=lambda row: (-row["cv_f1_mean"], row["algorithm"]))

# Modest grids intended for a reproducible classroom experiment.
PARAM_GRIDS = {
    "naive_bayes": {"model__classifier__var_smoothing": [1e-9, 1e-7, 1e-5]},
    "decision_tree": {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [1, 10]},
    "random_forest": {"model__n_estimators": [100, 200], "model__max_depth": [6, None]},
    "xgboost": {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1],
                "model__n_estimators": [100]},
    "svm": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", "auto"]},
}

def tune_models(dataset, split):
    searches = {}
    for algorithm in ALGORITHMS:
        search = GridSearchCV(make_pipeline(dataset, algorithm), PARAM_GRIDS[algorithm],
                              scoring=SCORING, refit="f1", cv=folds(), n_jobs=1,
                              error_score="raise")
        search.fit(split.X_train, split.y_train)
        searches[algorithm] = search
    return searches

def evaluate(model, split):
    """Research-only evaluation; backend evaluation is a separate team task."""
    y = split.y_test
    predictions = model.predict(split.X_test)
    probabilities = model.predict_proba(split.X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y, probabilities)
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]),
        "fpr": fpr, "tpr": tpr,
    }
