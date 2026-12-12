"""TG-15: create experiments, queue training, and read results."""
from django.shortcuts import get_object_or_404
from rest_framework.decorators import api_view
from rest_framework.response import Response
from apps.datasets.models import Dataset
from .models import Experiment, ModelKind


def experiment_data(run):
    return {"id": run.pk, "dataset": run.dataset.slug, "algorithm": run.algorithm,
            "status": run.status, "queued": run.started_at is not None, "best_params": run.best_params,
            "cv_results": run.cv_results, "test_results": run.test_results,
            "error_message": run.error_message, "created_at": run.created_at}


@api_view(["GET"])
def model_types(request):
    return Response({"results": [{"code": item.value, "name": item.label} for item in ModelKind]})


@api_view(["GET", "POST"])
def experiment_list(request):
    if request.method == "GET":
        return Response({"results": [experiment_data(run) for run in Experiment.objects.select_related("dataset").all()]})
    if not isinstance(request.data, dict):
        return Response({"detail": "A JSON object is required."}, status=400)
    slug = request.data.get("dataset")
    algorithm = request.data.get("algorithm")
    if not isinstance(slug, str) or algorithm not in ModelKind.values:
        return Response({"detail": "Select a dataset and supported classifier."}, status=400)
    dataset = get_object_or_404(Dataset, slug=slug, is_active=True)
    if Experiment.objects.filter(status__in=["pending", "running"], started_at__isnull=False).count() >= 10:
        return Response({"detail": "Training queue is full. Try again after existing runs finish."}, status=429)
    run = Experiment.objects.create(dataset=dataset, algorithm=algorithm)
    return Response(experiment_data(run), status=201)


@api_view(["GET"])
def experiment_detail(request, pk):
    return Response(experiment_data(get_object_or_404(Experiment, pk=pk)))


@api_view(["POST"])
def experiment_train(request, pk):
    run = get_object_or_404(Experiment, pk=pk, dataset__is_active=True)
    if Experiment.objects.filter(status__in=["pending", "running"], started_at__isnull=False).count() >= 10:
        return Response({"detail": "Training queue is full."}, status=429)
    # The explicit train request records a queued job. A separate worker claims it.
    from django.utils import timezone
    changed = Experiment.objects.filter(pk=pk, status=Experiment.Status.PENDING,
                                        started_at__isnull=True).update(started_at=timezone.now())
    if not changed:
        return Response({"detail": "Experiment already submitted."}, status=409)
    run.refresh_from_db()
    return Response(experiment_data(run), status=202)
