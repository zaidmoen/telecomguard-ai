"""TG-12: connect the classroom ML steps in order."""
from ml_engine.data_loader import load_dataset
from ml_engine.splitting import split_dataset
from ml_engine.cross_validation import build_pipeline, cross_validate_model
from ml_engine.tuning import tune_model
from ml_engine.evaluation import evaluate_model
from ml_engine.feature_importance import compute_feature_importance
from ml_engine.inference import build_feature_schema
from ml_engine.persistence import save_model


def train_experiment(asset_path, target_column, algorithm):
    dataset = load_dataset(asset_path, target_column)
    split = split_dataset(dataset)
    pipeline = build_pipeline(algorithm, dataset.metadata["numeric_features"],
                              dataset.metadata["categorical_features"])

    # 1. Baseline: five-fold cross-validation on the 70% training split.
    baseline = cross_validate_model(pipeline, split.X_train, split.y_train)
    # 2. Tune on training folds; GridSearchCV refits the best pipeline.
    model, params, search_results = tune_model(pipeline, algorithm, split.X_train, split.y_train)
    # 3. Only now use the untouched 30% test set.
    metrics = evaluate_model(model, split.X_test, split.y_test)
    metrics["feature_importance"] = compute_feature_importance(
        model, split.X_test, split.y_test, n_repeats=3)
    metrics["train_rows"] = len(split.X_train)
    metrics["test_rows"] = len(split.X_test)
    metrics["positive_class"] = dataset.metadata["positive_class"]
    # 4. Persist the complete fitted preprocessing + classifier pipeline.
    schema = build_feature_schema(split.X_train, dataset.metadata)
    return {
        "best_params": params,
        "cv_results": {"baseline": baseline, "search": search_results},
        "test_results": metrics,
        "feature_schema": schema,
        "artifact_path": save_model(model),
    }
