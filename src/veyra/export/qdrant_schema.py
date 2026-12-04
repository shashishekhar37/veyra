"""Qdrant collection layout shared by offline export and online bootstrap.

Each item point carries two named vectors (see ``veyra.export.manifest``):
``two_tower`` (cosine) and ``collab`` (dot product reproducing the ContentVAE score).
Requires ``qdrant-client`` (in both ``veyra-recsys[train]`` and ``veyra-recsys[serve]``).
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from qdrant_client.models import Distance, PointStruct, VectorParams

from veyra.export.manifest import (
    QDRANT_COLLAB_VECTOR,
    QDRANT_TWO_TOWER_VECTOR,
    CatalogItemPayload,
    collab_item_vectors,
    item_id_to_point_id,
)


def qdrant_vectors_config(two_tower_dim: int, collab_dim: int) -> dict[str, VectorParams]:
    """Named-vector config for the item collection."""
    return {
        QDRANT_TWO_TOWER_VECTOR: VectorParams(size=two_tower_dim, distance=Distance.COSINE),
        QDRANT_COLLAB_VECTOR: VectorParams(size=collab_dim, distance=Distance.DOT),
    }


def iter_point_batches(
    item_vectors: np.ndarray,
    payloads: list[CatalogItemPayload],
    *,
    batch_size: int = 256,
) -> Iterator[list[PointStruct]]:
    """Yield batches of Qdrant points with both named vectors and the serving payload."""
    vecs = np.asarray(item_vectors, dtype=np.float32)
    if vecs.shape[0] != len(payloads):
        raise ValueError(
            f"Vector count ({vecs.shape[0]}) does not match payload count ({len(payloads)})"
        )
    collab = collab_item_vectors(
        np.asarray([p.vae_item_emb for p in payloads], dtype=np.float32),
        np.asarray([p.vae_item_bias for p in payloads], dtype=np.float32),
    )
    for start in range(0, len(payloads), batch_size):
        end = min(start + batch_size, len(payloads))
        yield [
            PointStruct(
                id=item_id_to_point_id(payloads[i].item_id),
                vector={
                    QDRANT_TWO_TOWER_VECTOR: vecs[i].tolist(),
                    QDRANT_COLLAB_VECTOR: collab[i].tolist(),
                },
                payload={
                    "item_id": payloads[i].item_id,
                    "title": payloads[i].title,
                    "category": payloads[i].category,
                    "popularity_score": float(payloads[i].popularity_score),
                    "created_at": int(payloads[i].created_at),
                    "is_cold_item": bool(payloads[i].is_cold_item),
                },
            )
            for i in range(start, end)
        ]


def collab_dim(payloads: list[CatalogItemPayload]) -> int:
    """Dimension of the collab vector (VAE embedding + 1 bias slot)."""
    return len(payloads[0].vae_item_emb) + 1 if payloads else 1
