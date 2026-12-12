"""TG-08: choose hyperparameters using only the training partition."""
from sklearn.model_selection import GridSearchCV
from ml_engine.cross_validation import build_cv, check_training_data, SCORING

PARAM_GRIDS = {
    "naive_bayes": {"model__classifier__var_smoothing": [1e-9, 1e-7, 1e-5]},
    "decision_tree": {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [1, 10]},
    "random_forest": {"model__n_estimators": [100, 200], "model__max_depth": [6, None]},
    "xgboost": {"model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]},
    "svm": {"model__C": [0.1, 1, 10], "model__gamma": ["scale"]},
}


def tune_model(pipeline, algorithm, X_train, y_train):
    check_training_data(X_train, y_train)
    # Each fold fits its own preprocessing. Refit the winner on all training rows.
    search = GridSearchCV(
        pipeline, PARAM_GRIDS[algorithm], cv=build_cv(), scoring=SCORING,
        refit="f1", n_jobs=1, error_score="raise",
    )
    search.fit(X_train, y_train)
    rows = []
    for index, params in enumerate(search.cv_results_["params"]):
        rows.append({
            "params": params,
            "accuracy_mean": float(search.cv_results_["mean_test_accuracy"][index]),
            "accuracy_std": float(search.cv_results_["std_test_accuracy"][index]),
            "f1_mean": float(search.cv_results_["mean_test_f1"][index]),
            "f1_std": float(search.cv_results_["std_test_f1"][index]),
            "rank": int(search.cv_results_["rank_test_f1"][index]),
        })
    return search.best_estimator_, search.best_params_, sorted(rows, key=lambda row: row["rank"])
