"""TG-11: save and load only server-created fitted pipelines."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
import joblib
from sklearn.utils.validation import check_is_fitted

MODEL_DIR = Path(os.environ.get("TELECOMGUARD_MODEL_DIR", Path(__file__).resolve().parents[1] / "artifacts")).resolve()


def artifact_file(name):
    if Path(name).name != name or not name.endswith(".joblib"):
        raise ValueError("Invalid artifact name.")
    path = (MODEL_DIR / name).resolve()
    if path.parent != MODEL_DIR:
        raise ValueError("Invalid artifact location.")
    return path


def save_model(pipeline):
    check_is_fitted(pipeline)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{uuid4().hex}.joblib"
    with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        joblib.dump(pipeline, temporary, compress=3)
        temporary.replace(artifact_file(name))
    finally:
        temporary.unlink(missing_ok=True)
    return name


def load_model(name):
    # Joblib can execute code. Never load a user-supplied file or path.
    return joblib.load(artifact_file(name))
