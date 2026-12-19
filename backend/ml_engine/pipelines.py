"""Build the leakage-safe training pipeline for one classifier.

Order: feature engineering (stateless) -> preprocessing (fitted on the training
fold only) -> optional resampling (applied to the training fold only) -> model.
When a resampler is used an imbalanced-learn Pipeline is required, because it
skips the sampler at predict time, so validation and test rows are never
resampled.
"""
from sklearn.pipeline import Pipeline

from ml_engine.features import TelcoFeatureEngineer, engineered_feature_lists, is_supported
from ml_engine.models import build_model
from ml_engine.preprocessing import build_preprocessor


def build_sampler(name):
    if name is None:
        return None
    if name == "smote":
        from imblearn.over_sampling import SMOTE  # optional, used by experiments only
        return SMOTE(random_state=42)
    raise ValueError(f"Unsupported resampling method: {name!r}")


def build_pipeline(algorithm: str, data, feature_engineering: bool = True, sampler=None):
    numeric = data.metadata["numeric_features"]
    categorical = data.metadata["categorical_features"]
    engineer = feature_engineering and is_supported(data.features)
    numeric, categorical = engineered_feature_lists(numeric, categorical, engineer)
    steps = []
    if engineer:
        steps.append(("features", TelcoFeatureEngineer()))
    steps.append(("preprocess", build_preprocessor(numeric, categorical)))
    resampler = build_sampler(sampler)
    if resampler is not None:
        steps.append(("sampler", resampler))
        steps.append(("model", build_model(algorithm)))
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps)
    steps.append(("model", build_model(algorithm)))
    return Pipeline(steps)
