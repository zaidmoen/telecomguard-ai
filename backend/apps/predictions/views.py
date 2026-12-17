from functools import lru_cache
import math
import pandas as pd
from rest_framework.decorators import api_view
from rest_framework.response import Response
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from ml_engine.data_loader import load_dataset
from ml_engine.preprocessing import build_preprocessor
from ml_engine.models import build_model
from ml_engine.splitting import split_dataset
from ml_engine.evaluation import evaluate_model

ALGORITHMS = ("naive_bayes", "decision_tree", "random_forest", "xgboost", "svm")

@lru_cache(maxsize=1)
def dataset():
    return load_dataset("curated/telco_churn.csv", "Churn")

@lru_cache(maxsize=5)
def fitted(algorithm):
    data = dataset()
    split = split_dataset(data)
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(data.metadata["numeric_features"], data.metadata["categorical_features"])),
        ("model", build_model(algorithm)),
    ])
    pipeline.fit(split.X_train, split.y_train)
    return pipeline

@api_view(["GET"])
def schema(request):
    data = dataset()
    fields = []
    for name in data.features:
        series = data.features[name].dropna()
        if name in data.metadata["numeric_features"] and name != "SeniorCitizen":
            fields.append({"name": name, "type": "number", "default": float(series.median())})
        else:
            options = sorted(str(v) for v in series.unique())
            fields.append({"name": name, "type": "select", "options": options, "default": str(series.mode().iloc[0])})
    return Response({"fields": fields})

@api_view(["POST"])
def predict(request):
    algorithm = request.data.get("algorithm")
    values = request.data.get("features")
    if algorithm not in (*ALGORITHMS, "all") or not isinstance(values, dict):
        return Response({"error": "Invalid algorithm or features."}, status=400)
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
        return Response({"error": "Enter valid values for every feature."}, status=400)
    frame = pd.DataFrame([row], columns=data.features.columns)
    results = []
    for key in ALGORITHMS if algorithm == "all" else (algorithm,):
        model = fitted(key)
        results.append({"algorithm": key, "prediction": int(model.predict(frame)[0]), "probability": float(model.predict_proba(frame)[0, 1])})
    return Response({"results": results})

@api_view(["GET"])
def metrics(request):
    algorithm = request.query_params.get("algorithm")
    if algorithm not in ALGORITHMS:
        return Response({"error": "Invalid algorithm."}, status=400)
    split = split_dataset(dataset())
    model = fitted(algorithm)
    scores = cross_val_score(model, split.X_train, split.y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1")
    return Response({**evaluate_model(model, split.X_test, split.y_test), "cv_f1": scores.tolist()})
