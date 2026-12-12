"""Read-only dataset catalog and real exploration."""
from django.shortcuts import get_object_or_404
from rest_framework.decorators import api_view
from rest_framework.response import Response
from ml_engine.data_loader import load_dataset
from ml_engine.data_exploration import explore_dataset
from .models import Dataset
from .serializers import DatasetPublicSerializer


@api_view(["GET"])
def dataset_list(request):
    catalog = Dataset.objects.filter(is_active=True)
    return Response({"results": DatasetPublicSerializer(catalog, many=True).data})


@api_view(["GET"])
def dataset_detail(request, slug):
    entry = get_object_or_404(Dataset, slug=slug, is_active=True)
    return Response(DatasetPublicSerializer(entry).data)


@api_view(["GET"])
def dataset_exploration(request, slug):
    entry = get_object_or_404(Dataset, slug=slug, is_active=True)
    try:
        data = load_dataset(entry.asset_path, entry.target_column)
        return Response(explore_dataset(data))
    except (ValueError, OSError):
        return Response({"detail": "Dataset asset is unavailable or invalid."}, status=422)
