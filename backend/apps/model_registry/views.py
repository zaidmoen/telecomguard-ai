from rest_framework.decorators import api_view
from rest_framework.response import Response
from .models import SavedModel


@api_view(["GET"])
def model_list(request):
    models = SavedModel.objects.filter(experiment__status="completed", experiment__dataset__is_active=True).select_related("experiment__dataset")
    return Response({"results": [
        {"id": model.pk, "experiment_id": model.experiment_id,
         "dataset": model.experiment.dataset.slug, "algorithm": model.experiment.algorithm,
         "feature_schema": model.feature_schema}
        for model in models
    ]})
