# TelecomGuard AI

**Customer churn intelligence · An-Najah National University · Machine Learning, Fall 2026**

An interactive machine learning workspace for exploring telecom customer data, training and comparing five classifiers, and estimating individual customer churn risk.

## Application

| Workspace | Capability |
| --- | --- |
| Overview | Live dataset statistics and workflow navigation |
| Dataset Explorer | Record preview and feature schema |
| Data Quality | Missing values, IQR diagnostics, scaling and encoding |
| Training Studio | Train or load classifiers, inspect CV folds and hyperparameters |
| Model Comparison | Test metrics, ROC curves, confusion matrices and feature importance |
| Prediction Lab | Schema-driven customer inputs and model predictions |

## Dataset and methodology

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 records, 19 input features, 1,869 churn cases (26.54%). The customer identifier is excluded. Eleven missing TotalCharges values are detected after parsing. Duplicate feature profiles and IQR-flagged observations are retained rather than automatically discarded.

- Stratified 70/30 split: 4,930 training and 2,113 test records; seed 42.
- Numeric median imputation and standardization; categorical most-frequent imputation and one-hot encoding.
- Preprocessing and estimator are combined in a pipeline fitted within each training fold.
- Stratified five-fold GridSearchCV, reporting accuracy and F1; refit on F1.
- Independent held-out evaluation and training-set permutation importance.
- Joblib persistence of fitted pipelines and metrics; cache keys include dataset fingerprint and library versions.

## Measured results

Results captured from the local application on December 17, 2026. Percentages are rounded.

| Classifier | CV F1 | Test accuracy | Precision | Recall | Test F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Bayes | 59.37% | 69.14% | 45.60% | 83.96% | 59.10% | 80.74% |
| Decision Tree | 55.52% | 77.71% | 58.59% | 54.72% | 56.59% | 78.53% |
| Random Forest | 58.48% | 80.36% | 67.30% | 50.62% | 57.78% | 84.21% |
| XGBoost | 59.41% | 80.03% | 65.98% | 51.16% | 57.63% | 84.18% |
| SVM | 57.40% | 79.56% | 64.69% | 50.62% | 56.80% | 79.79% |

XGBoost is selected by training CV F1, narrowly ahead of Naive Bayes. Random Forest achieves the highest test accuracy and AUC; Naive Bayes achieves the highest test recall and F1. The small CV difference does not establish statistically significant superiority. Test metrics are not used for model selection.

## Architecture

```mermaid
flowchart LR
    A[React + TypeScript] --> B[Django REST API]
    B --> C[Prediction and quality services]
    C --> D[ML engine]
    D --> E[Curated CSV]
    D --> F[Preprocessing and classifiers]
    F --> G[Joblib artifact store]
```

HTTP adapters delegate business logic to framework-independent ML services. The frontend consumes versioned JSON endpoints. CSV uploads are intentionally unsupported.

## Run locally

Prerequisites: Python 3.11+, Node.js and npm.

### Backend (PowerShell)

```powershell
git clone https://github.com/zaidmoen/telecomguard-ai.git
cd telecomguard-ai
git switch feat/live-prediction
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python manage.py migrate
python manage.py seed_datasets
python manage.py runserver 127.0.0.1:8000
```

On macOS/Linux use `python3 -m venv .venv`, `source .venv/bin/activate` and `cp .env.example .env`. Keep the backend running.

### Frontend (second terminal, repository root)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The development API runs on port 8000. First model evaluation may take several minutes. Subsequent requests can reuse saved artifacts in `backend/artifacts/` (override with `MODEL_ARTIFACT_DIR`). Only load trusted joblib files.

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/v1/health/ | API health |
| GET | /api/v1/datasets/ | Registered dataset catalog |
| GET | /api/v1/model-types/ | Classifier metadata |
| GET | /api/v1/dataset-preview/ | Active dataset schema and sample |
| GET | /api/v1/data-quality/ | Preprocessing diagnostics |
| GET | /api/v1/predictions/schema/ | Customer input schema |
| GET | /api/v1/predictions/metrics/?algorithm=xgboost | Train/load and evaluate |
| POST | /api/v1/predictions/ | Predict using algorithm and features |

Prediction requests accept an `algorithm` key (or `all`) and a `features` object populated from the schema endpoint.

## Repository layout

```text
backend/
  apps/predictions/    HTTP adapters
  ml_engine/          Data processing, training, evaluation, persistence
  data/curated/       Public dataset
frontend/src/pages/   Interactive analytics workspaces
notebooks/            Research experiments
docs/                 Project documentation
```

## Team

- Zaid Mayyalleh
- Mahmoud Adham
- Saif Abuzaroor

## Verification and limitations

Local screenshots and measured results demonstrate the application workflow. Online deployment and independent artifact reload verification remain to be completed. Predictions are estimates, not guaranteed outcomes; the dataset is not representative of every telecom population. Do not commit secrets, local databases or generated model artifacts.
