"""Root routes. All APIs are grouped under /api/v1/."""
from django.contrib import admin
from django.urls import include, path
from apps.model_registry.views import model_list
from apps.predictions.views import prediction_create

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/v1/", include("apps.core.urls")),
    path("api/v1/datasets/", include("apps.datasets.urls")),
    path("api/v1/", include("apps.experiments.urls")),
    path("api/v1/models/", model_list, name="saved-model-list"),
    path("api/v1/predictions/", prediction_create, name="prediction-create"),
]
