"""Run with python manage.py train_worker (one worker for the classroom demo)."""
import logging
import time
from django.core.management.base import BaseCommand
from django.db import transaction
from django.utils import timezone
from apps.experiments.models import Experiment
from apps.model_registry.models import SavedModel
from ml_engine.training import train_experiment
from ml_engine.persistence import artifact_file

logger = logging.getLogger(__name__)


def process_next():
    run = Experiment.objects.filter(status="pending", started_at__isnull=False).order_by("started_at").first()
    if run is None:
        return False
    if not Experiment.objects.filter(pk=run.pk, status="pending").update(status="running", started_at=timezone.now()):
        return True
    result = None
    try:
        result = train_experiment(run.dataset.asset_path, run.dataset.target_column, run.algorithm)
        with transaction.atomic():
            SavedModel.objects.create(experiment=run, artifact_path=result["artifact_path"],
                                      feature_schema=result["feature_schema"])
            Experiment.objects.filter(pk=run.pk).update(
                status="completed", best_params=result["best_params"],
                cv_results=result["cv_results"], test_results=result["test_results"],
                finished_at=timezone.now())
    except Exception:
        logger.exception("Experiment %s failed", run.pk)
        if result is not None:
            try:
                artifact_file(result["artifact_path"]).unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove orphan artifact")
        Experiment.objects.filter(pk=run.pk).update(
            status="failed", error_message="Training failed. Check the worker logs.",
            finished_at=timezone.now())
    return True


class Command(BaseCommand):
    help = "Process queued ML experiments in order."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true")

    def handle(self, *args, **options):
        while True:
            worked = process_next()
            if options["once"]:
                return
            if not worked:
                time.sleep(2)
