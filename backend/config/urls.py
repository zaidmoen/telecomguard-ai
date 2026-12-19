from django.contrib import admin
from django.urls import include, path
from apps.predictions import views

urlpatterns = [
    path("api/v1/dataset-preview/", views.dataset_preview),
    path("api/v1/data-quality/", views.quality),
    path("admin/", admin.site.urls),
    path("api/v1/", include("apps.core.urls")),
    path("api/v1/datasets/", include("apps.datasets.urls")),
    path("api/v1/", include("apps.experiments.urls")),
    path("api/v1/predictions/schema/", views.schema),
    path("api/v1/predictions/", views.predict),
    path("api/v1/predictions/metrics/", views.metrics),
]
