from django.shortcuts import get_object_or_404
from rest_framework.decorators import api_view
from rest_framework.response import Response
from apps.model_registry.models import SavedModel
from ml_engine.persistence import load_model
from ml_engine.inference import predict


@api_view(["POST"])
def prediction_create(request):
    if not isinstance(request.data, dict):
        return Response({"detail": "A JSON object is required."}, status=400)
    model_id = request.data.get("model_id")
    if isinstance(model_id, bool) or not isinstance(model_id, int):
        return Response({"detail": "An integer model_id is required."}, status=400)
    model = get_object_or_404(SavedModel, pk=model_id, experiment__status="completed",
                              experiment__dataset__is_active=True)
    if request.data.get("dataset") != model.experiment.dataset.slug:
        return Response({"detail": "Model and dataset do not match."}, status=400)
    try:
        result = predict(load_model(model.artifact_path), request.data.get("features"), model.feature_schema)
    except ValueError as error:
        return Response({"detail": str(error)}, status=400)
    except OSError:
        return Response({"detail": "Saved model is unavailable."}, status=503)
    return Response({"model_id": model.pk, **result})
