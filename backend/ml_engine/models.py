"""Build unfitted baseline classifiers for the five supported algorithms."""

from scipy.sparse import issparse
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def _to_dense(features):
    """Convert the sparse output of one-hot encoding only when required."""
    return features.toarray() if issparse(features) else features


def build_model(algorithm: str, *, random_state: int = 42) -> BaseEstimator:
    """Build a fresh classifier from an API algorithm key.

    All classifiers expose fit, predict, and predict_proba. They accept either
    dense or sparse transformed features and use the loader's binary 0/1 labels.
    The caller should fit the preprocessor and classifier on training data only.
    """
    match algorithm:
        case "naive_bayes":
            # Standardized numeric features can be negative and GaussianNB
            # needs dense input. Keep conversion local to this classifier.
            return Pipeline([
                ("to_dense", FunctionTransformer(_to_dense)),
                ("classifier", GaussianNB()),
            ])
        case "decision_tree":
            return DecisionTreeClassifier(random_state=random_state)
        case "random_forest":
            return RandomForestClassifier(random_state=random_state)
        case "xgboost":
            return XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            )
        case "svm":
            # SVC(probability=True) is deprecated in scikit-learn 1.9 and removed in
            # 1.11. This is the documented equivalent: one SVC refitted on all data
            # plus a sigmoid (Platt) calibrator learned from internal 5-fold CV.
            return CalibratedClassifierCV(
                SVC(random_state=random_state), method="sigmoid", cv=5, ensemble=False
            )
        case _:
            raise ValueError(f"Unsupported classification algorithm: {algorithm!r}")
