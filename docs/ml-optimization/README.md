# ML performance optimization

Branch `feat/ml-performance-optimization`, built on `feat/live-prediction`.
Goal: raise churn-class F1 and recall while keeping precision and accuracy reasonable,
without changing the evaluation protocol and without using the test set for any decision.

All measured numbers are in [RESULTS.md](RESULTS.md), generated from the JSON files in
[results/](results/) by `python -m ml_engine.experiments report`. Nothing in that file is typed by hand.

## 1. Audit of the original pipeline

| # | Finding | Effect |
| --- | --- | --- |
| A1 | Every model used the fixed rule "churn if probability ≥ 0.50". | With 26.5% churn, 0.50 is too strict. XGBoost ranked customers well (ROC AUC 84.18%) but caught only 51.16% of churners. |
| A2 | Very small hyperparameter grids: 2–4 candidates per model, Random Forest fixed at 100 trees, Naive Bayes `var_smoothing` limited to 1e-9 / 1e-7. | Naive Bayes produced extreme probabilities; the trees could not regularize. |
| A3 | No class-imbalance handling of any kind. | The loss treats a missed churner and a false alarm as equally costly. |
| A4 | `TotalCharges` is blank for the 11 customers with `tenure = 0`; the pipeline imputed the training median (≈1,389). | A customer billed for zero months was told to have paid 1,389. |
| A5 | "No internet service" / "No phone service" repeated `InternetService` / `PhoneService` in seven columns. | Seven redundant one-hot columns, which matter for Naive Bayes and SVM distances. |
| A6 | `SVC(probability=True)` is deprecated in scikit-learn 1.9 and removed in 1.11, while `requirements.txt` allows `<2.0`. | The SVM would stop working on a fresh install. |
| A7 | `npm run build` failed on ten strict TypeScript index-access errors. | The frontend could not produce a production build. |

## 2. Protocol (unchanged, enforced in code)

- Stratified 70/30 split with seed 42 (4,930 training, 2,113 test rows).
- Stratified 5-fold CV (shuffled, seed 42) on the training split for every search.
- Feature engineering is row-wise and stateless; preprocessing is fitted inside each training fold.
- SMOTE runs inside an imbalanced-learn pipeline, so it only resamples training folds and never touches validation or test rows.
- The threshold is chosen from out-of-fold training predictions only.
- Model and configuration selection use CV F1 only. The test set is scored once, at the end, for reporting.

Leakage is covered by tests. `test_thresholds.py` uses a "memorizer" classifier that would reveal any row
scored by a model that had seen it. `test_features.py` checks that the engineered features do not depend on
which rows were used to fit.

## 3. Experiments and why each works

Each configuration changes one idea. Every configuration is evaluated with the same nested procedure:
search with 5-fold CV, then **nested 5×5 CV** of the threshold step. In each outer fold the threshold is
picked from inner out-of-fold predictions of the outer training part, then scored on the outer fold, which
the threshold never saw. Choosing a threshold and scoring it on the same predictions would overstate F1;
the nested estimate avoids that.

| Config | Change | Why it can help |
| --- | --- | --- |
| `baseline` | Original grids (reproduces the December 17 numbers exactly). | Reference point. |
| `expanded_search` | Wider spaces (A2): randomized search for trees, XGBoost and SVM, grid for Naive Bayes. | Regularization (depth, leaf size, pruning, subsampling) and smoothing settings the small grids never tried. |
| `class_weighting` | The weighting option becomes part of the search: `class_weight`, `scale_pos_weight` or NB `priors`. "Off" stays a candidate. | Errors on the minority class cost more during training, so the model learns boundaries that favour churners. |
| `smote` | Synthetic churn examples, created inside each training fold only. | Balances the training data without discarding rows. |
| `features_only` | Wider search + feature engineering (A4, A5, and new features), no weighting. | `AvgMonthlyCharges`, `ChargeDelta` (recent price rise), `ServiceCount`, `ProtectionCount` and `AutoPayment` summarize churn drivers in single columns that simpler models can use. |
| `feature_engineering` | Class weighting + feature engineering. | Tests whether the two effects add up. |

**Threshold optimization (all configurations).** The probability ranking (ROC AUC) is fixed by the model;
the threshold decides where on that ranking we say "churn". Lowering it trades precision for recall.
Maximizing F1 on out-of-fold training predictions finds the best point on that trade-off. For a model whose
probabilities are already balanced by weighting or smoothing, the search can land back near 0.50 by itself.
XGBoost with weighting chose 0.53; Naive Bayes chose 0.50.

## 4. Retention rule

A technique is kept for a classifier only if, compared with `expanded_search` (which already includes the
threshold step), its nested CV F1 is higher on average **and** higher in at least 4 of the 5 paired folds.
The folds are identical across configurations, so the comparison is paired. A gain that appears in only 2–3
folds is treated as noise. The rule is implemented in `ml_engine/experiments.py::select_final`.

| Classifier | Retained | Not retained |
| --- | --- | --- |
| Naive Bayes | Wider search, feature engineering, threshold | Priors (never chosen), SMOTE (2/5) |
| Decision Tree | Wider search, feature engineering, threshold | Class weighting (2/5), SMOTE (2/5) |
| Random Forest | Wider search, feature engineering, threshold | Class weighting (2/5), SMOTE (2/5) |
| XGBoost | Wider search, class weighting, threshold | SMOTE (2/5), feature engineering (1/5 alone, 3/5 with weighting) |
| SVM | Wider search, threshold | Class weighting (3/5), SMOTE (3/5), feature engineering (2/5) |

SMOTE did not meet the rule for any classifier, so it is not part of the app. `imbalanced-learn` is only a
development dependency for reproducing the experiment.

## 5. Findings

1. **Threshold optimization delivers most of the gain.** With the *original* grids, tuning only the
   threshold raised nested CV F1 for every classifier, by 1.8 (Decision Tree) to 6.1 (SVM) points. The models already ranked churners
   well; the 0.50 cut-off was the bottleneck.
2. **Class weighting and threshold tuning mostly do the same job.** Both move the decision boundary towards
   churners. For the trees and the SVM, weighting added nothing once the threshold was tuned. XGBoost is the
   exception (+0.97 points, 4/5 folds), plausibly because `scale_pos_weight` changes how its trees are built,
   not only where they are cut.
3. **Feature engineering helps the models that cannot build interactions themselves.** It helped Naive Bayes
   and the single Decision Tree, and Random Forest slightly. XGBoost already learns these interactions and did
   not benefit.
4. **SMOTE did not help.** Interpolating between one-hot encoded customers creates unrealistic profiles,
   and weighting or thresholds achieve the same rebalancing without synthetic data.
5. **Trade-off.** Test recall rose from 51–55% to 69–76% for the tree models and the SVM; precision fell
   accordingly (XGBoost: 65.98% → 56.98%) and accuracy dropped by 0.4–3.4 points for those four models.
   Naive Bayes moved the other way (accuracy +6.7, precision +7.8, recall −12.1 points), because the
   wider smoothing range removed its extreme probabilities. This is the intended
   trade-off for churn: missing a churner usually costs more than contacting a loyal customer.
6. **Honest caveat on the test set.** With 2,113 test rows, the F1 standard error is about ±2 points. On the
   test set, the original grids plus threshold tuning alone already reach F1 levels similar to the fully
   optimized models. The gains from wider search, weighting and features are supported by paired CV evidence,
   but they are too small to show up reliably on a single test split.

## 6. Reproduce

```bash
cd backend
python -m pip install -r requirements-dev.txt
python -m ml_engine.experiments cv baseline expanded_search class_weighting smote features_only feature_engineering
python -m ml_engine.experiments select
python -m ml_engine.experiments test baseline
python -m ml_engine.experiments test features_only class_weighting expanded_search
python -m ml_engine.experiments report
```

The CV stage takes about an hour on two CPU cores. Results depend on library versions; the versions used
are recorded in each JSON file.
