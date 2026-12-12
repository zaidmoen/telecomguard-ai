# Integration tests

Run from backend: `python manage.py test`.
The workflow test trains a real decision tree with a small parameter grid, verifies five folds, validates saved-model compatibility and exercises inference. Existing model-factory and split tests remain in ml_engine.
