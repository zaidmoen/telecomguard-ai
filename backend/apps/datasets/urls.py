from django.urls import path
from .views import dataset_detail, dataset_list, dataset_exploration

urlpatterns = [
    path("", dataset_list, name="dataset-list"),
    path("<slug:slug>/", dataset_detail, name="dataset-detail"),
    path("<slug:slug>/exploration/", dataset_exploration, name="dataset-exploration"),
]
