"""Decision-threshold optimization from out-of-fold (OOF) predictions.

A classifier outputs a churn probability; the default rule "churn if p >= 0.5"
is arbitrary when only ~26% of customers churn. Here the threshold is chosen to
maximise churn-class F1 using probabilities each training customer received
from a model that never saw that customer (stratified 5-fold CV on the 70%
training split). The held-out test set is never used.

`nested_threshold_cv` gives an honest CV estimate of the whole procedure: in
each outer fold the threshold is chosen from inner OOF predictions of the outer
training part only, then scored on the untouched outer validation fold.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

N_SPLITS = 5
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.5
THRESHOLD_GRID = np.round(np.arange(0.01, 0.991, 0.01), 2)


def build_cv(random_state: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)


def _rows(data, index):
    return data.iloc[index] if hasattr(data, "iloc") else data[index]


def oof_probabilities(estimator, X, y, cv=None) -> np.ndarray:
    """Churn probability for every row, predicted by a model fitted without that row."""
    cv = cv or build_cv()
    proba = np.empty(len(y), dtype=float)
    for train_idx, valid_idx in cv.split(X, y):
        model = clone(estimator).fit(_rows(X, train_idx), _rows(y, train_idx))
        proba[valid_idx] = model.predict_proba(_rows(X, valid_idx))[:, 1]
    return proba


def classification_scores(y_true, proba, threshold: float) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def threshold_curve(y_true, proba, grid=THRESHOLD_GRID) -> list:
    """Precision, recall and F1 of the churn class at each candidate threshold."""
    curve = []
    for threshold in grid:
        scores = classification_scores(y_true, proba, float(threshold))
        curve.append({"threshold": float(threshold), "precision": scores["precision"],
                      "recall": scores["recall"], "f1": scores["f1"]})
    return curve


def select_threshold(y_true, proba, grid=THRESHOLD_GRID) -> float:
    """Threshold with the highest F1; ties go to the value closest to 0.5."""
    best = max(threshold_curve(y_true, proba, grid),
               key=lambda row: (round(row["f1"], 12), -abs(row["threshold"] - DEFAULT_THRESHOLD)))
    return best["threshold"]


def _summary(folds: list) -> dict:
    out = {}
    for metric in folds[0]:
        values = [fold[metric] for fold in folds]
        out[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                       "folds": [float(v) for v in values]}
    return out


def nested_threshold_cv(estimator, X, y, outer_cv=None, inner_cv=None) -> dict:
    """Honest 5-fold CV of "fit model + pick threshold from inner OOF predictions".

    Returns per-fold thresholds, CV scores at the tuned threshold and at 0.5, and
    the full outer OOF probabilities. The latter are OOF predictions for every
    training row and are reused to choose the deployment threshold.
    """
    outer_cv = outer_cv or build_cv()
    inner_cv = inner_cv or build_cv()
    y = np.asarray(y)
    oof = np.empty(len(y), dtype=float)
    tuned, default, thresholds = [], [], []
    for train_idx, valid_idx in outer_cv.split(X, y):
        X_fit, y_fit = _rows(X, train_idx), y[train_idx]
        inner = oof_probabilities(estimator, X_fit, y_fit, inner_cv)
        threshold = select_threshold(y_fit, inner)
        model = clone(estimator).fit(X_fit, y_fit)
        proba = model.predict_proba(_rows(X, valid_idx))[:, 1]
        oof[valid_idx] = proba
        thresholds.append(threshold)
        tuned.append(classification_scores(y[valid_idx], proba, threshold))
        default.append(classification_scores(y[valid_idx], proba, DEFAULT_THRESHOLD))
    return {"fold_thresholds": thresholds, "tuned": _summary(tuned),
            "default": _summary(default), "oof_probabilities": oof}
