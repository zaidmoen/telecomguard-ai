"""TG-13: validate raw customer features and predict with a fitted pipeline."""
import math
import pandas as pd


def build_feature_schema(X, metadata):
    fields = {}
    for name in X.columns:
        if name in metadata["numeric_features"]:
            fields[name] = {"type": "number"}
        else:
            fields[name] = {"type": "category", "choices": sorted(X[name].dropna().astype(str).unique().tolist())}
    return fields


def validate_features(values, schema):
    if not isinstance(values, dict) or set(values) != set(schema):
        raise ValueError("Supply exactly the fields in the saved model schema.")
    row = {}
    for name, field in schema.items():
        value = values[name]
        if field["type"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
            row[name] = float(value)
        else:
            if not isinstance(value, str) or value not in field["choices"]:
                raise ValueError(f"Invalid category for {name}.")
            row[name] = value
    return pd.DataFrame([row])


def predict(pipeline, values, schema):
    X = validate_features(values, schema)
    # JSON object keys may be reordered in storage; use the fitted column names.
    X = X[list(pipeline.feature_names_in_)]
    label = int(pipeline.predict(X)[0])
    probability = float(pipeline.predict_proba(X)[0, 1])
    return {"class": label, "churn_probability": probability,
            "confidence": probability if label == 1 else 1 - probability}
