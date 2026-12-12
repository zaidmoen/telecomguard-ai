# ML discussion guide

The implementation is intentionally split into one module per course concept.
Use the notebooks for experiments and the backend for the same workflow through HTTP.

| Step | Concept / scikit-learn tool | File |
| --- | --- | --- |
| 1 | X = features, y = target (No=0, Yes=1) | data_loader.py |
| 2 | Missing values and class balance | data_exploration.py |
| 3 | Stratified 70/30 split (random_state=42) | splitting.py |
| 4 | Median, most frequent, OneHotEncoder, StandardScaler | preprocessing.py |
| 5 | GaussianNB, DecisionTree, RandomForest, XGBClassifier, SVC | models.py |
| 6 | Pipeline + StratifiedKFold(n_splits=5) + cross_validate | cross_validation.py |
| 7 | GridSearchCV(refit="f1") | tuning.py |
| 8 | Accuracy, Precision, Recall, F1, ROC-AUC | evaluation.py |
| 9 | Permutation importance | feature_importance.py |
| 10 | joblib.dump / joblib.load | persistence.py |
| 11 | predict / predict_proba | inference.py |

Read training.py first: it calls these modules in order.

## Questions to revise

- Why stratify? Preserve the proportion of churn and non-churn in both partitions.
- Why fit preprocessing inside a pipeline? Each fold learns its own imputation, scaling and category encoding. The test set never influences fitted transformations.
- Why five-fold CV? Each training sample is validated once; mean and standard deviation summarize performance and variability.
- Why F1 for tuning? Churn is imbalanced; accuracy alone can conceal poor detection. F1 balances precision and recall for the churn class.
- Accuracy = (TP + TN) / (TP + TN + FP + FN).
- Precision = TP / (TP + FP); Recall = TP / (TP + FN).
- F1 = 2 * Precision * Recall / (Precision + Recall).
- ROC plots TPR against FPR over thresholds. AUC measures ranking performance.
- Select the best classifier by training CV F1, never by held-out test metrics. Grid-search CV is used for selection, not an unbiased estimate of final generalization.
- Why permutation importance? Shuffling an original column and measuring the decrease in AUC works with any of the five fitted pipelines. It measures association, not causation.
- Why Joblib? The fitted model and its preprocessing are saved together, avoiding retraining at prediction time. Only server-produced artifacts may be loaded.
