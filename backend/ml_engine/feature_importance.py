# Identifies which input features influence model predictions.
# Prepares feature-importance results for visualization.
from sklearn.inspection import permutation_importance


def compute_feature_importance(model, X_test, y_test, n_repeats=10, random_state=42) -> list[dict]:
    """Rank input features by how much shuffling each one lowers the model's AUC on the test set."""
    result = permutation_importance(
        model, X_test, y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
    )

    importances = [
        {"feature": str(name), "importance": float(mean), "std": float(std)}
        for name, mean, std in zip(X_test.columns, result.importances_mean, result.importances_std)
    ]
    return sorted(importances, key=lambda item: item["importance"], reverse=True)