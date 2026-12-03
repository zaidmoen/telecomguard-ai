# ML Engine

The ML engine contains the initial data preparation and classifier definitions (TG-01–TG-08) and placeholders for subsequent training and evaluation tasks. Datasets are selected from a predefined library; users cannot upload CSV files.

## Implemented modules

| Module | Purpose |
| --- | --- |
| `data_loader.py` | Loads and validates a curated CSV, removes customer identifiers, separates X and y, and returns feature metadata. |
| `data_exploration.py` | Summarizes row/feature counts, feature types, missing values and class distribution. |
| `preprocessing.py` | Builds an unfitted ColumnTransformer with imputation, numerical scaling and categorical one-hot encoding. |
| `splitting.py` | Splits the raw features and target together, stratified 70/30 with seed 42. |
| `models.py` | Creates fresh, unfitted instances of the five required classifiers. |
| `cross_validation.py` | Stratified 5-fold CV on the training split. Each fold re-fits preprocessing and model together, and the result holds mean, std and per-fold accuracy and F1. |
| `tuning.py` | Hyperparameter search per classifier on the training split only (grid for small spaces, randomized for Random Forest and XGBoost). The best candidate is chosen by F1 and re-fitted on the whole training split. |

## Usage example

From the `backend/` directory, after installing dependencies:

```python
from ml_engine.data_loader import load_dataset
from ml_engine.data_exploration import explore_dataset
from ml_engine.preprocessing import build_preprocessor
from ml_engine.splitting import split_dataset
from ml_engine.models import build_model
from ml_engine.cross_validation import cross_validate_algorithms
from ml_engine.tuning import tune_algorithms

dataset = load_dataset("curated/telco_churn.csv", "Churn")
summary = explore_dataset(dataset)
X_train, X_test, y_train, y_test = split_dataset(dataset)

preprocessor = build_preprocessor(
    dataset.metadata["numeric_features"],
    dataset.metadata["categorical_features"],
)
classifier = build_model("random_forest")
# Both are unfitted by design. Fit only within the training pipeline.
```

The Telco dataset uses No = 0 and Yes = 1 for the target. The loader currently supports binary classification.

## Pending modules and integration

- `training.py`: compose the preprocessor and classifier into a fitted pipeline.
- `evaluation.py` and `feature_importance.py`: held-out test metrics and suitable feature explanations.
- `persistence.py` and `inference.py`: compatible saved pipelines and predictions.
- Dedicated ML API endpoints and frontend integration.

## Review follow-ups

- Add unit tests for valid and invalid dataset paths, schema and target validation, exploration statistics and preprocessing.
- Improve numeric column inference with missing values and duplicate CSV header checks.
- Combine the preprocessor and estimator in one pipeline to prevent leakage inside cross-validation. Fit on training folds only and reserve the test set for final evaluation.

No model training or prediction is implemented yet.
