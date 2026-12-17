"""HTTP adapters for the prediction application."""
from rest_framework.decorators import api_view
from rest_framework.response import Response
from ml_engine import prediction_service as service


@api_view(["GET"])
def schema(request):
    return Response(service.schema())


@api_view(["POST"])
def predict(request):
    try:
        return Response(service.predict(
            request.data.get("algorithm"), request.data.get("features")
        ))
    except service.InvalidInput as exc:
        return Response({"error": str(exc)}, status=400)


@api_view(["GET"])
def metrics(request):
    try:
        return Response(service.metrics(request.query_params.get("algorithm")))
    except service.InvalidInput as exc:
        return Response({"error": str(exc)}, status=400)


@api_view(["GET"])
def quality(request):
    from ml_engine.quality_service import quality_report
    return Response(quality_report())


@api_view(["GET"])
def dataset_preview(request):
    from ml_engine.quality_service import dataset_preview as preview
    return Response(preview())
