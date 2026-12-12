"""TG-19: test real training, leakage boundaries and the API workflow."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from django.core.management import call_command
from django.test import TestCase
from rest_framework.test import APIClient
from ml_engine.data_loader import load_dataset
from ml_engine.splitting import split_dataset
from ml_engine.cross_validation import build_pipeline, cross_validate_model
from ml_engine.tuning import tune_model
from ml_engine.persistence import artifact_file
from apps.experiments.management.commands.train_worker import process_next


class MLWorkflowTests(TestCase):
    def setUp(self):
        call_command("seed_datasets")
        self.api = APIClient()
        self.data = load_dataset("curated/telco_churn.csv", "Churn")

    def test_exploration_matches_curated_data(self):
        response = self.api.get("/api/v1/datasets/telco-churn/exploration/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["n_rows"], len(self.data.features))
        self.assertEqual(sum(row["count"] for row in response.data["class_distribution"].values()),
                         len(self.data.target))
        self.assertNotIn("customerID", response.data["missing_values"])

    def test_pipeline_fits_only_training_rows(self):
        split = split_dataset(self.data)
        pipeline = build_pipeline("decision_tree", self.data.metadata["numeric_features"],
                                  self.data.metadata["categorical_features"])
        scores = cross_validate_model(pipeline, split.X_train, split.y_train)
        self.assertEqual(len(scores["f1_folds"]), 5)
        # cross_validate clones the unfitted pipeline instead of fitting it globally.
        self.assertFalse(hasattr(pipeline.named_steps["preprocessor"], "transformers_"))
        with patch("ml_engine.tuning.PARAM_GRIDS", {"decision_tree": {"model__max_depth": [3]}}):
            model, _, _ = tune_model(pipeline, "decision_tree", split.X_train, split.y_train)
        scaler = model.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scale"]
        self.assertEqual(int(scaler.n_samples_seen_), len(split.X_train))
        self.assertTrue(set(split.X_train.index).isdisjoint(split.X_test.index))

    def test_real_train_save_reload_and_prediction(self):
        with TemporaryDirectory() as directory, patch("ml_engine.persistence.MODEL_DIR", Path(directory)):
            run = self.api.post("/api/v1/experiments/", {"dataset": "telco-churn", "algorithm": "decision_tree"}, format="json")
            self.assertEqual(run.status_code, 201)
            url = f"/api/v1/experiments/{run.data['id']}/"
            self.assertEqual(self.api.post(url + "train/", {}, format="json").status_code, 202)
            self.assertEqual(self.api.post(url + "train/", {}, format="json").status_code, 409)
            with patch("ml_engine.tuning.PARAM_GRIDS", {"decision_tree": {"model__max_depth": [3]}}):
                self.assertTrue(process_next())
            finished = self.api.get(url).data
            self.assertEqual(finished["status"], "completed")
            self.assertGreaterEqual(finished["test_results"]["roc"]["auc"], 0)
            self.assertEqual(len(finished["cv_results"]["baseline"]["f1_folds"]), 5)
            model = self.api.get("/api/v1/models/").data["results"][0]
            self.assertNotIn("artifact_path", model)
            row = split_dataset(self.data).X_train.dropna().iloc[0]
            values = {key: float(row[key]) if spec["type"] == "number" else str(row[key])
                      for key, spec in model["feature_schema"].items()}
            body = {"model_id": model["id"], "dataset": "telco-churn", "features": values}
            result = self.api.post("/api/v1/predictions/", body, format="json")
            self.assertEqual(result.status_code, 200)
            self.assertIn(result.data["class"], (0, 1))
            self.assertEqual(self.api.post("/api/v1/predictions/", {**body, "dataset": "wrong"}, format="json").status_code, 400)
            self.assertEqual(self.api.post("/api/v1/predictions/", {**body, "features": {}}, format="json").status_code, 400)
            self.assertEqual(len(list(Path(directory).glob("*.joblib"))), 1)

    def test_artifact_path_cannot_escape(self):
        with self.assertRaises(ValueError):
            artifact_file("../untrusted.joblib")
