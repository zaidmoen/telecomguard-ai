# TelecomGuard AI

Django REST + React/TypeScript platform for telecom customer churn classification.
Five models, one reproducible ML workflow, and a curated dataset. No CSV uploads.

## Run locally (Windows)

From the repository root:

```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
python manage.py migrate
python manage.py seed_datasets
python manage.py runserver
```

In another terminal, from backend with the same virtual environment:
```powershell
python manage.py train_worker
```

In a third terminal, from the repository root:
```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Django runs on port 8000.
On Linux/macOS use python3, source .venv/bin/activate and cp.

## Workflow

1. Choose the bundled Telco Customer Churn dataset (target Churn).
2. View real dataset exploration.
3. Train one model or all five. The worker processes queued experiments.
4. Compare baseline CV and tuned CV; choose the best model by training CV F1.
5. View independent test metrics, ROC curve, confusion matrix, feature importance.
6. Select a compatible saved model and enter new features.

The 70/30 stratified split uses seed 42. GridSearchCV and five-fold cross-validation receive the training partition only. Imputation, scaling and encoding are inside each estimator pipeline. Joblib stores fitted pipelines in backend/artifacts; never load untrusted artifacts.

## Study / verification

- [Study guide](docs/study-guide.md): step-by-step explanation and formulas.
- [Notebooks](notebooks/README.md): classroom-style experiments.
- [API contracts](docs/api-contracts.md)
- [Assignment coverage](docs/assignment-coverage.md)
- [Report and demo outline](docs/report-and-demo.md)

Backend tests: from backend, run python manage.py test.
Frontend checks: from frontend, run npm run build.

A Docker Compose configuration is included for a persistent single-host demo. See [deployment](docs/deployment.md). Container execution and public deployment have not been verified.
Do not publish real customer data, credentials, local databases or model artifacts.
