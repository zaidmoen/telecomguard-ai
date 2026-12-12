# API v1 contracts

All paths begin with /api/v1/. JSON only. No upload API.

| Method | Path | Response |
| --- | --- | --- |
| GET | health/ | Liveness |
| GET | datasets/ | Active catalog |
| GET | datasets/<slug>/ | Dataset metadata |
| GET | datasets/<slug>/exploration/ | EDA statistics |
| GET | model-types/ | Five supported algorithms |
| GET | experiments/ | Recorded jobs |
| POST | experiments/ | Create pending job: dataset, algorithm |
| POST | experiments/<id>/train/ | Queue once (202); duplicate submission 409 |
| GET | experiments/<id>/ | Status, baseline CV, search results, test metrics |
| GET | models/ | Completed saved models with input schema |
| POST | predictions/ | model_id, dataset, features → class and probabilities |

Run one Django train_worker process to consume queued jobs.
All scores are measured on the registered dataset. A failed run exposes a generic error; details remain in worker logs.
