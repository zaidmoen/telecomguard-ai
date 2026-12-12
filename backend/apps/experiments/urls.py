from django.urls import path
from .views import model_types, experiment_list, experiment_detail, experiment_train

urlpatterns = [
    path("model-types/", model_types, name="model-types"),
    path("experiments/", experiment_list, name="experiment-list"),
    path("experiments/<int:pk>/", experiment_detail, name="experiment-detail"),
    path("experiments/<int:pk>/train/", experiment_train, name="experiment-train"),
]
