# Report and presentation preparation

## Report structure

1. Abstract: binary classification of telecom customer churn.
2. Dataset: source, target, data dictionary, actual EDA results.
3. Method: 70/30 stratified split; median and categorical imputation; one-hot encoding and standardization inside the pipeline.
4. Algorithms: Naive Bayes, Decision Tree, Random Forest, XGBoost, SVM.
5. Evaluation: baseline 5-fold mean/std; training-only hyperparameter tuning; held-out accuracy, precision, recall, F1 and AUC.
6. Results: insert real comparison table from the application after training.
7. Explainability: permutation feature importance of the CV-selected model.
8. Conclusion: limitations, class imbalance, future work.

## Presentation / demo sequence

- Introduce the problem and curated dataset.
- Show Data Explorer (actual counts, missing values and class balance).
- Train all five models and show job status.
- Compare completed results; explain why CV F1 chooses the winner.
- Show confusion matrix, ROC and feature importance.
- Pick a saved model, enter a new customer and show prediction.
- Explain leakage prevention and reproducibility.
- Record the running application and capture screenshots after deployment.

No scores, screenshots or video are fabricated in this outline.
