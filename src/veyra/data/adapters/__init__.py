"""Dataset adapters converting public & enterprise datasets into Veyra's 3-file contract."""

from __future__ import annotations

from veyra.data.adapters.amazon_video import AMAZON_VIDEO_URLS, AmazonVideoAdapter
from veyra.data.adapters.base import DatasetAdapter, build_text_embeddings, download_file
from veyra.data.adapters.movielens import MOVIELENS_URLS, MovieLensAdapter
from veyra.data.adapters.retailrocket import (
    RETAILROCKET_EVENT_WEIGHTS,
    RetailRocketAdapter,
)
from veyra.data.adapters.synthetic import SyntheticCustomerAdapter

ADAPTER_REGISTRY: dict[str, type[DatasetAdapter]] = {
    "movielens": MovieLensAdapter,
    "amazon-video": AmazonVideoAdapter,
    "retailrocket": RetailRocketAdapter,
    "synthetic-customer": SyntheticCustomerAdapter,
}


def get_adapter(dataset_name: str) -> DatasetAdapter:
    """Instantiate a registered dataset adapter by CLI dataset name."""
    cls = ADAPTER_REGISTRY.get(dataset_name)
    if cls is None:
        supported = ", ".join(sorted(ADAPTER_REGISTRY.keys()))
        raise ValueError(f"Unknown dataset {dataset_name!r}; supported datasets: {supported}")
    return cls()


__all__ = [
    "ADAPTER_REGISTRY",
    "AMAZON_VIDEO_URLS",
    "AmazonVideoAdapter",
    "DatasetAdapter",
    "MOVIELENS_URLS",
    "MovieLensAdapter",
    "RETAILROCKET_EVENT_WEIGHTS",
    "RetailRocketAdapter",
    "SyntheticCustomerAdapter",
    "build_text_embeddings",
    "download_file",
    "get_adapter",
]
