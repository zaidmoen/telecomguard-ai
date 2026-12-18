from functools import lru_cache
import math
import pandas as pd
from ml_engine.model_store import load_or_train
from ml_engine.data_loader import load_dataset

class InvalidInput(ValueError):
    pass

ALGORITHMS = ("naive_bayes", "decision_tree", "random_forest", "xgboost", "svm")

@lru_cache(maxsize=1)
def dataset():
    return load_dataset("curated/telco_churn.csv", "Churn")

@lru_cache(maxsize=5)
def fitted(algorithm):
    return load_or_train(dataset(), algorithm)

def schema():
    data = dataset()
    fields = []
    for name in data.features:
        series = data.features[name].dropna()
        if name in data.metadata["numeric_features"] and name != "SeniorCitizen":
            fields.append({"name": name, "type": "number", "default": float(series.median())})
        else:
            options = sorted(str(v) for v in series.unique())
            fields.append({"name": name, "type": "select", "options": options, "default": str(series.mode().iloc[0])})
    return {"fields": fields}

def predict(algorithm, values):
    if algorithm not in (*ALGORITHMS, "all") or not isinstance(values, dict):
        raise InvalidInput("Invalid algorithm or features.")
    data = dataset()
    row = {}
    try:
        for name in data.features:
            value = values[name]
            if name in data.metadata["numeric_features"]:
                value = float(value)
                if not math.isfinite(value) or value < 0 or (name == "SeniorCitizen" and value not in (0, 1)):
                    raise ValueError(name)
            elif value not in data.features[name].dropna().unique():
                raise ValueError(name)
            row[name] = value
    except (KeyError, ValueError, TypeError):
        raise InvalidInput("Enter valid values for every feature.")
    frame = pd.DataFrame([row], columns=data.features.columns)
    results = []
    for key in ALGORITHMS if algorithm == "all" else (algorithm,):
        model = fitted(key)["pipeline"]
        results.append({"algorithm": key, "prediction": int(model.predict(frame)[0]),
                        "probability": float(model.predict_proba(frame)[0, 1]),
                        "threshold": float(getattr(model, "threshold", 0.5))})
    return {"results": results}

def metrics(algorithm):
    if algorithm not in ALGORITHMS:
        raise InvalidInput("Invalid algorithm.")
    return fitted(algorithm)["metrics"]
