"""ONNX export, parity verification, and Qdrant/Redis serving store loaders.

The manifest and store constants need only the core install; ``ONNXExporter`` needs
``pip install "veyra-recsys[train]"`` and is imported on first use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from veyra._lazy import lazy_getattr
from veyra.export.manifest import (
    DEFAULT_QDRANT_COLLECTION,
    QDRANT_COLLAB_VECTOR,
    QDRANT_TWO_TOWER_VECTOR,
    REDIS_ITEM_PREFIX,
    REDIS_SEEN_PREFIX,
    REDIS_SESSION_PREFIX,
    REDIS_STREAM_KEY,
    REDIS_TRENDING_KEY,
    CatalogItemPayload,
    ExportManifest,
    ParityReport,
    artifacts_fingerprint,
    collab_item_vectors,
    collab_user_vector,
    item_id_to_point_id,
)

_EXPORTS: dict[str, str] = {"ONNXExporter": "veyra.export.onnx_exporter"}

__all__ = [
    "DEFAULT_QDRANT_COLLECTION",
    "CatalogItemPayload",
    "ExportManifest",
    "ONNXExporter",
    "ParityReport",
    "QDRANT_COLLAB_VECTOR",
    "QDRANT_TWO_TOWER_VECTOR",
    "REDIS_ITEM_PREFIX",
    "REDIS_SEEN_PREFIX",
    "REDIS_SESSION_PREFIX",
    "REDIS_STREAM_KEY",
    "REDIS_TRENDING_KEY",
    "artifacts_fingerprint",
    "collab_item_vectors",
    "collab_user_vector",
    "item_id_to_point_id",
]

__getattr__, __dir__ = lazy_getattr(__name__, _EXPORTS, globals())

if TYPE_CHECKING:
    from veyra.export.onnx_exporter import ONNXExporter
