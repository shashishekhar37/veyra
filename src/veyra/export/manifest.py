"""Lightweight export manifest and serving-store constants.

This module only depends on NumPy and Pydantic so the serving stack (``veyra-recsys[serve]``)
can read exported artifacts without installing PyTorch, LightGBM or the ONNX converters.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from veyra.models.features import RANKER_FEATURE_NAMES

DEFAULT_QDRANT_COLLECTION = "veyra_items"
REDIS_ITEM_PREFIX = "veyra:item:"
REDIS_SESSION_PREFIX = "veyra:session:"
REDIS_SEEN_PREFIX = "veyra:seen:"
REDIS_TRENDING_KEY = "veyra:trending"
REDIS_STREAM_KEY = "veyra:events"

# Qdrant named vectors: two candidate sources feed the ranker.
# "two_tower": cosine over TwoTower item vectors (content-aware; carries cold-start retrieval).
# "collab": dot product reproducing the ContentVAE score ``latent . item_emb + item_bias``,
# which recalls 3x more warm-user test items than the two-tower alone on MovieLens 1M.
QDRANT_TWO_TOWER_VECTOR = "two_tower"
QDRANT_COLLAB_VECTOR = "collab"


class ParityReport(BaseModel):
    """Numerical parity verification results between native model and ONNX Runtime."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    max_abs_diff: float
    mean_abs_diff: float
    tolerance: float
    passed: bool
    num_samples: int


class ExportManifest(BaseModel):
    """Persisted metadata describing exported ONNX models and serving feature contracts."""

    model_config = ConfigDict(extra="forbid")

    user_encoder_file: str = "user_encoder.onnx"
    ranker_file: str = "ranker.onnx"
    content_dim: int
    vae_dim: int
    output_dim: int
    num_items: int
    num_entities: int
    qdrant_collection: str = DEFAULT_QDRANT_COLLECTION
    ranker_features: list[str] = Field(default_factory=lambda: list(RANKER_FEATURE_NAMES))
    user_encoder_parity: ParityReport
    ranker_parity: ParityReport
    reference_timestamp: int
    # ContentVAE user encoder for computing collaborative latents of users created live.
    # Optional so artifacts exported before it existed still load (live latents stay zero).
    vae_encoder_file: str | None = None
    vae_encoder_parity: ParityReport | None = None

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ExportManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class CatalogItemPayload:
    """Metadata stored per item across Qdrant payloads and Redis hashes."""

    item_id: str
    title: str
    category: str
    popularity_score: float
    created_at: int
    is_cold_item: bool
    content_embedding: list[float]
    vae_item_emb: list[float]
    vae_item_bias: float = 0.0  # absent in artifacts exported before collab retrieval


def collab_item_vectors(vae_item_embs: np.ndarray, vae_item_bias: np.ndarray) -> np.ndarray:
    """Item side of the collab vector: ``[vae_item_emb, bias]`` (searched by dot product)."""
    embs = np.asarray(vae_item_embs, dtype=np.float32)
    bias = np.asarray(vae_item_bias, dtype=np.float32).reshape(-1, 1)
    return np.hstack([embs, bias]).astype(np.float32)


def collab_user_vector(vae_latent: np.ndarray) -> np.ndarray:
    """User side of the collab vector: ``[latent, 1]``, so the dot product is the VAE score."""
    latent = np.asarray(vae_latent, dtype=np.float32).reshape(-1)
    return np.concatenate([latent, np.ones(1, dtype=np.float32)])


def item_id_to_point_id(item_id: str) -> str:
    """Deterministic UUIDv5 mapping from arbitrary string item_id to Qdrant point ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"veyra:item:{item_id}"))


#: Files whose bytes define a model version as served (models, vectors, catalog payloads)
FINGERPRINT_FILES: tuple[str, ...] = (
    "export_manifest.json",
    "item_vectors.npy",
    "item_payloads.json",
    "user_encoder.onnx",
    "ranker.onnx",
)


def artifacts_fingerprint(artifacts_dir: str | Path, length: int = 12) -> str:
    """Short, stable hash identifying one exported model version.

    Two artifact directories with the same fingerprint serve identically. Used to give each
    model version its own Qdrant collection, so a rolling upgrade never mixes one version's
    vectors with another version's user encoder.
    """
    digest = hashlib.sha256()
    root = Path(artifacts_dir)
    for name in FINGERPRINT_FILES:
        path = root / name
        if not path.exists():
            continue
        digest.update(name.encode())
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()[:length]
