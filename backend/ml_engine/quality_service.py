from functools import lru_cache
import numpy as np
import pandas as pd
from ml_engine.data_loader import DATA_DIR, load_dataset
from ml_engine.preprocessing import build_preprocessor
from ml_engine.splitting import split_dataset


@lru_cache(maxsize=1)
def quality_report():
    asset = "curated/telco_churn.csv"
    raw = pd.read_csv(DATA_DIR / asset)
    data = load_dataset(asset, "Churn")
    train, test, y_train, y_test = split_dataset(data)
    numeric = data.metadata["numeric_features"]
    categorical = data.metadata["categorical_features"]
    processor = build_preprocessor(numeric, categorical)
    transformed = processor.fit_transform(train)
    numeric_pipe = processor.named_transformers_["numeric"]
    scaled = numeric_pipe.transform(train[numeric])
    missing = []
    for name in data.features:
        missing.append({"feature": name, "raw": int(raw[name].isna().sum()),
                        "parsed": int(data.features[name].isna().sum()),
                        "train": int(train[name].isna().sum()), "after": int(pd.isna(scaled[:, numeric.index(name)].toarray() if hasattr(scaled[:, numeric.index(name)], "toarray") else scaled[:, numeric.index(name)]).sum()) if name in numeric else int(pd.isna(processor.named_transformers_["categorical"].named_steps["impute"].transform(train[categorical])[:, categorical.index(name)]).sum())})
    distributions = []
    for i, name in enumerate(numeric):
        values = train[name].dropna().to_numpy(dtype=float)
        if not len(values):
            continue
        q1, median, q3 = np.quantile(values, [.25, .5, .75])
        low, high = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
        flags = (values < low) | (values > high)
        inliers = values[~flags]
        counts, edges = np.histogram(values, bins=12)
        after_counts, after_edges = np.histogram(scaled[:, i], bins=12)
        distributions.append({"feature": name, "min": float(values.min()), "max": float(values.max()),
            "q1": float(q1), "median": float(median), "q3": float(q3),
            "lower": float(low), "upper": float(high), "outliers": int(flags.sum()),
            "whisker_low": float(inliers.min()), "whisker_high": float(inliers.max()),
            "outlier_points": np.unique(values[flags]).tolist(),
            "observed": len(values), "binary": bool(len(np.unique(values)) <= 2),
            "mean_before": float(values.mean()), "std_before": float(values.std()),
            "mean_after": float(scaled[:, i].mean()), "std_after": float(scaled[:, i].std()),
            "histogram": counts.tolist(), "edges": edges.tolist(),
            "scaled_histogram": after_counts.tolist(), "scaled_edges": after_edges.tolist()})
    encoder = processor.named_transformers_["categorical"].named_steps["encode"]
    return {"rows": len(raw), "raw_columns": raw.shape[1], "features": data.features.shape[1],
        "encoded_features": transformed.shape[1], "train_rows": len(train), "test_rows": len(test),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_profiles": int(data.features.duplicated().sum()),
        "missing": missing, "numeric": distributions,
        "encoding": [{"feature": name, "categories": [str(v) for v in cats]} for name, cats in zip(categorical, encoder.categories_)],
        "class_balance": {"stay": int((data.target == 0).sum()), "churn": int((data.target == 1).sum()),
                          "train_churn": int(y_train.sum()), "test_churn": int(y_test.sum())}}


@lru_cache(maxsize=1)
def dataset_preview():
    data = load_dataset("curated/telco_churn.csv", "Churn")
    frame = data.features.copy()
    frame["Churn"] = data.target.map({0: "No", 1: "Yes"})
    import json
    return {"rows": len(frame), "features": data.features.shape[1],
            "columns": [{"name": c, "type": "target" if c == "Churn" else
                         "numeric" if c in data.metadata["numeric_features"] else "categorical",
                         "missing": int(frame[c].isna().sum()),
                         "unique": int(frame[c].nunique())} for c in frame.columns],
            "preview": json.loads(frame.head(20).to_json(orient="records")),
            "churn": int(data.target.sum())}
