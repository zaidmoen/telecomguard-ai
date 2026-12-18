"""Reproducible performance-optimization experiments for the five classifiers.

Usage (from backend/):
    python -m ml_engine.experiments cv baseline expanded_search class_weighting smote features_only feature_engineering
    python -m ml_engine.experiments select
    python -m ml_engine.experiments test baseline
    python -m ml_engine.experiments report

`cv` only touches the 70% training split: hyperparameter search with stratified
5-fold CV, then nested 5x5 CV of out-of-fold threshold optimization. `test`
fits the chosen configurations once and scores them on the 30% held-out test
set for the final report; its numbers are never used to choose anything.
Results are written to docs/ml-optimization/results/<stage>-<config>.json.
"""
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, RandomizedSearchCV

from ml_engine.data_loader import load_dataset
from ml_engine.evaluation import evaluate_model
from ml_engine.pipelines import build_pipeline
from ml_engine.search_spaces import BASELINE_GRIDS, optimized_search
from ml_engine.splitting import split_dataset
from ml_engine.thresholds import (
    DEFAULT_THRESHOLD, RANDOM_STATE, build_cv, nested_threshold_cv, select_threshold,
)

ALGORITHMS = ("naive_bayes", "decision_tree", "random_forest", "xgboost", "svm")
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}
RESULTS_DIR = Path(__file__).resolve().parents[2] / "docs" / "ml-optimization" / "results"

# Each configuration changes one idea relative to the one it builds on.
CONFIGS = {
    "baseline": {"space": "baseline", "class_weighting": False, "feature_engineering": False,
                 "sampler": None, "description": "Original pipeline and small grids (December 17 results)."},
    "expanded_search": {"space": "optimized", "class_weighting": False, "feature_engineering": False,
                        "sampler": None, "description": "Wider hyperparameter spaces only."},
    "class_weighting": {"space": "optimized", "class_weighting": True, "feature_engineering": False,
                        "sampler": None, "description": "Wider spaces + class weighting as a searchable option."},
    "smote": {"space": "optimized", "class_weighting": False, "feature_engineering": False,
              "sampler": "smote", "description": "Wider spaces + SMOTE applied inside each training fold."},
    "features_only": {"space": "optimized", "class_weighting": False, "feature_engineering": True,
                      "sampler": None, "description": "Wider spaces + engineered features, no class weighting."},
    "feature_engineering": {"space": "optimized", "class_weighting": True, "feature_engineering": True,
                            "sampler": None, "description": "Class weighting configuration + engineered features."},
}


def _legacy_svm_pipeline(data):
    """The exact baseline SVM (SVC(probability=True)) when this scikit-learn still has it."""
    from sklearn.pipeline import Pipeline
    from sklearn.svm import SVC
    from ml_engine.preprocessing import build_preprocessor
    try:
        SVC(probability=True)
    except TypeError:
        return None, None
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(data.metadata["numeric_features"], data.metadata["categorical_features"])),
        ("model", SVC(probability=True, random_state=RANDOM_STATE)),
    ])
    return pipeline, {"model__C": [0.5, 2], "model__gamma": ["scale"]}


def make_search(algorithm, config, data, n_jobs=2):
    pipeline = build_pipeline(algorithm, data, config["feature_engineering"], config["sampler"])
    common = dict(scoring=SCORING, refit="f1", cv=build_cv(), n_jobs=n_jobs, error_score="raise")
    if config["space"] == "baseline":
        grid = BASELINE_GRIDS[algorithm]
        if algorithm == "svm":
            legacy, legacy_grid = _legacy_svm_pipeline(data)
            if legacy is not None:
                pipeline, grid = legacy, legacy_grid
        return GridSearchCV(pipeline, grid, **common)
    kind, space, n_iter = optimized_search(algorithm, config["class_weighting"])
    if kind == "grid":
        return GridSearchCV(pipeline, space, **common)
    return RandomizedSearchCV(pipeline, space, n_iter=n_iter, random_state=RANDOM_STATE, **common)


def _plain(value):
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.item() if hasattr(value, "item") else value


def run_cv(config_name, algorithms=ALGORITHMS):
    config = CONFIGS[config_name]
    data = load_dataset("curated/telco_churn.csv", "Churn")
    split = split_dataset(data)
    path = RESULTS_DIR / f"cv-{config_name}.json"
    report = json.loads(path.read_text()) if path.exists() else {"config": config_name, **config, "models": {}}
    for algorithm in algorithms:
        if algorithm in report["models"]:
            continue
        started = time.time()
        search = make_search(algorithm, config, data)
        search.fit(split.X_train, split.y_train)
        best = search.best_index_
        search_cv = {m: {"mean": float(search.cv_results_[f"mean_test_{m}"][best]),
                         "std": float(search.cv_results_[f"std_test_{m}"][best])} for m in SCORING}
        estimator = clone(search.best_estimator_)
        nested = nested_threshold_cv(estimator, split.X_train, split.y_train)
        deploy_threshold = select_threshold(split.y_train.to_numpy(), nested["oof_probabilities"])
        report["models"][algorithm] = {
            "best_params": {k: _plain(v) for k, v in search.best_params_.items()},
            "candidates": len(search.cv_results_["params"]),
            "search_cv_at_0_5": search_cv,
            "nested_cv_default_threshold": nested["default"],
            "nested_cv_tuned_threshold": nested["tuned"],
            "fold_thresholds": nested["fold_thresholds"],
            "deployment_threshold": deploy_threshold,
            "seconds": round(time.time() - started, 1),
        }
        _write(path, report)
        tuned = nested["tuned"]["f1"]["mean"]
        print(f"[{config_name}] {algorithm:14s} search F1@0.5 {search_cv['f1']['mean']:.4f} | "
              f"nested F1@0.5 {nested['default']['f1']['mean']:.4f} | nested F1@tuned {tuned:.4f} "
              f"(t={deploy_threshold}) | {time.time() - started:.0f}s", flush=True)
    return report


def run_test(config_name, algorithms=ALGORITHMS):
    """Fit each configuration once on the training split and score the held-out test set."""
    cv_report = json.loads((RESULTS_DIR / f"cv-{config_name}.json").read_text())
    config = CONFIGS[config_name]
    data = load_dataset("curated/telco_churn.csv", "Churn")
    split = split_dataset(data)
    out = {"config": config_name, "models": {}}
    for algorithm in algorithms:
        entry = cv_report["models"][algorithm]
        search = make_search(algorithm, config, data)
        pipeline = clone(search.estimator).set_params(**entry["best_params"])
        pipeline.fit(split.X_train, split.y_train)
        threshold = entry["deployment_threshold"]
        tuned = FixedThresholdClassifier(pipeline, threshold=threshold).fit(split.X_train, split.y_train)
        default = evaluate_model(pipeline, split.X_test, split.y_test)
        optimized = evaluate_model(tuned, split.X_test, split.y_test)
        for result in (default, optimized):
            result["roc_auc"] = result.pop("roc")["auc"]
        out["models"][algorithm] = {"threshold": threshold, "test_at_0_5": default, "test_at_threshold": optimized}
        print(f"[test {config_name}] {algorithm:14s} t={threshold:.2f} "
              f"F1 {default['f1']:.4f} -> {optimized['f1']:.4f} | recall {default['recall']:.4f} -> "
              f"{optimized['recall']:.4f} | AUC {optimized['roc_auc']:.4f}", flush=True)
    _write(RESULTS_DIR / f"test-{config_name}.json", out)
    return out


REFERENCE = "expanded_search"
CANDIDATES = ("class_weighting", "smote", "features_only", "feature_engineering")
MIN_FOLD_WINS = 4


def select_final():
    """Apply the retention rule to the saved CV results (training split only).

    Start from wider search + OOF threshold. A candidate configuration replaces it
    only if its nested CV F1 is higher on average AND higher in at least 4 of the
    5 paired outer folds (identical folds across configurations). Among
    qualifying candidates the highest mean wins.
    """
    cv = {p.stem[3:]: json.loads(p.read_text())["models"] for p in RESULTS_DIR.glob("cv-*.json")}
    selection = {}
    for algorithm in ALGORITHMS:
        ref = np.array(cv[REFERENCE][algorithm]["nested_cv_tuned_threshold"]["f1"]["folds"])
        best, evidence = REFERENCE, {}
        for name in CANDIDATES:
            folds = np.array(cv[name][algorithm]["nested_cv_tuned_threshold"]["f1"]["folds"])
            diff = folds - ref
            wins = int((diff > 0).sum())
            evidence[name] = {"mean_gain": float(diff.mean()), "fold_wins": wins}
            qualifies = diff.mean() > 0 and wins >= MIN_FOLD_WINS
            if qualifies and folds.mean() > np.mean(cv[best][algorithm]["nested_cv_tuned_threshold"]["f1"]["folds"]):
                best = name
        selection[algorithm] = {"config": best, "cv_f1": cv[best][algorithm]["nested_cv_tuned_threshold"]["f1"]["mean"],
                                "evidence_vs_reference": evidence}
    winner = max(selection, key=lambda a: selection[a]["cv_f1"])
    result = {"rule": f"mean nested CV F1 gain > 0 and >= {MIN_FOLD_WINS}/5 paired fold wins vs {REFERENCE}",
              "models": selection, "selected_classifier": winner}
    _write(RESULTS_DIR / "final-selection.json", result)
    return result


LABELS = {"naive_bayes": "Naive Bayes", "decision_tree": "Decision Tree", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "svm": "SVM"}


def _pct(value):
    return f"{100 * value:.2f}%"


def build_report():
    """Render RESULTS.md from the saved JSON files (no hand-typed numbers)."""
    cv = {p.stem[3:]: json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("cv-*.json"))}
    test = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("test-*.json"))}
    order = [name for name in CONFIGS if name in cv]
    lines = ["# Optimization results", "",
             "Generated by `python -m ml_engine.experiments report` from `results/*.json`.", "",
             "All CV numbers use only the 70% training split (stratified 5-fold, seed 42).",
             "`F1 @ 0.50` is the hyperparameter-search CV F1 with the default decision rule.",
             "`Nested F1 @ tuned` is the honest CV F1 when the threshold is chosen from inner",
             "out-of-fold predictions and scored on an outer fold the threshold never saw.", ""]
    lines += ["## Cross-validation F1 by configuration", "",
              "| Classifier | " + " | ".join(f"{c} @0.50 / tuned" for c in order) + " |",
              "| --- |" + " ---: |" * len(order)]
    for algorithm in ALGORITHMS:
        cells = []
        for name in order:
            entry = cv[name]["models"].get(algorithm)
            cells.append("—" if entry is None else
                         f"{_pct(entry['search_cv_at_0_5']['f1']['mean'])} / "
                         f"**{_pct(entry['nested_cv_tuned_threshold']['f1']['mean'])}**")
        lines.append(f"| {LABELS[algorithm]} | " + " | ".join(cells) + " |")
    lines += ["", "## Tuned-threshold CV detail (nested 5-fold)", ""]
    for name in order:
        lines += [f"### {name}", "", CONFIGS[name]["description"], "",
                  "| Classifier | Threshold | Fold thresholds | Accuracy | Precision | Recall | F1 (± std) | ROC AUC |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for algorithm, entry in cv[name]["models"].items():
            t = entry["nested_cv_tuned_threshold"]
            folds = ", ".join(f"{v:.2f}" for v in entry["fold_thresholds"])
            lines.append(f"| {LABELS[algorithm]} | {entry['deployment_threshold']:.2f} | {folds} | "
                         f"{_pct(t['accuracy']['mean'])} | {_pct(t['precision']['mean'])} | {_pct(t['recall']['mean'])} | "
                         f"{_pct(t['f1']['mean'])} ± {_pct(t['f1']['std'])} | {_pct(t['roc_auc']['mean'])} |")
        lines.append("")
    final_path = RESULTS_DIR / "final-selection.json"
    if final_path.exists():
        final = json.loads(final_path.read_text())
        lines += ["## Retained configuration per classifier", "", f"Rule: {final['rule']}.", "",
                  "| Classifier | Retained configuration | Nested CV F1 | Evidence (gain, fold wins) |",
                  "| --- | --- | ---: | --- |"]
        for algorithm, entry in final["models"].items():
            ev = "; ".join(f"{k}: {100 * v['mean_gain']:+.2f} pts, {v['fold_wins']}/5"
                           for k, v in entry["evidence_vs_reference"].items())
            lines.append(f"| {LABELS[algorithm]} | {entry['config']} | {_pct(entry['cv_f1'])} | {ev} |")
        lines += ["", f"Selected classifier by CV F1: **{LABELS[final['selected_classifier']]}**.", ""]
        if "baseline" in test:
            lines += ["## Baseline vs optimized (held-out test set, reported once)", "",
                      "| Classifier | Version | Threshold | CV F1 | Accuracy | Precision | Recall | F1 | ROC AUC |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for algorithm, entry in final["models"].items():
                base = test["baseline"]["models"][algorithm]["test_at_0_5"]
                base_cv = cv["baseline"]["models"][algorithm]["search_cv_at_0_5"]["f1"]["mean"]
                opt = test[entry["config"]]["models"][algorithm]
                o = opt["test_at_threshold"]
                lines.append(f"| {LABELS[algorithm]} | baseline | 0.50 | {_pct(base_cv)} | {_pct(base['accuracy'])} | "
                             f"{_pct(base['precision'])} | {_pct(base['recall'])} | {_pct(base['f1'])} | {_pct(base['roc_auc'])} |")
                lines.append(f"| {LABELS[algorithm]} | optimized | {opt['threshold']:.2f} | {_pct(entry['cv_f1'])} | {_pct(o['accuracy'])} | "
                             f"{_pct(o['precision'])} | {_pct(o['recall'])} | {_pct(o['f1'])} | {_pct(o['roc_auc'])} |")
            lines += ["", "Baseline CV F1 is the original grid-search score at 0.50; optimized CV F1 is the nested "
                      "estimate of the full procedure including threshold selection.", ""]
    if test:
        lines += ["## Held-out test set by configuration (reported once, never used for decisions)", ""]
        for name, report in test.items():
            lines += [f"### {name}", "", "| Classifier | Threshold | Accuracy | Precision | Recall | F1 | ROC AUC |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for algorithm, entry in report["models"].items():
                for label, key, thr in (("0.50", "test_at_0_5", 0.5), ("tuned", "test_at_threshold", entry["threshold"])):
                    m = entry[key]
                    lines.append(f"| {LABELS[algorithm]} ({label}) | {thr:.2f} | {_pct(m['accuracy'])} | {_pct(m['precision'])} | "
                                 f"{_pct(m['recall'])} | {_pct(m['f1'])} | {_pct(m['roc_auc'])} |")
            lines.append("")
    env = next(iter(cv.values()))["environment"]
    lines += [f"Environment: Python {env['python']}, scikit-learn {env['scikit_learn']}, xgboost {env['xgboost']}.", ""]
    (RESULTS_DIR.parent / "RESULTS.md").write_text("\n".join(lines))


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    report["environment"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                             "xgboost": xgboost.__version__, "numpy": np.__version__,
                             "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Precision is ill-defined")
    stage, *names = sys.argv[1:]
    if stage == "select":
        print(json.dumps(select_final(), indent=2))
    if stage == "report":
        build_report()
    for name in names:
        (run_cv if stage == "cv" else run_test)(name)
