"""Zero-skew ONNX export for UserTower & LightGBMRanker plus Qdrant/Redis store loaders."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxmltools
import onnxruntime as ort
import torch
from onnxmltools.convert.common.data_types import FloatTensorType
from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType

from veyra.export.manifest import (  # re-exported for backwards compatibility
    DEFAULT_QDRANT_COLLECTION,
    REDIS_ITEM_PREFIX,
    REDIS_SEEN_PREFIX,
    REDIS_SESSION_PREFIX,
    REDIS_STREAM_KEY,
    REDIS_TRENDING_KEY,
    CatalogItemPayload,
    ExportManifest,
    ParityReport,
    item_id_to_point_id,
)
from veyra.export.qdrant_schema import collab_dim, iter_point_batches, qdrant_vectors_config
from veyra.models.content_vae import ContentVAE, ContentVAEUserEncoder
from veyra.models.features import NUM_RANKER_FEATURES
from veyra.models.ranker import LightGBMRanker
from veyra.models.two_tower import USER_STATS_DIM, UserTower

__all__ = [
    "ONNX_OPSET",
    "DEFAULT_QDRANT_COLLECTION",
    "REDIS_ITEM_PREFIX",
    "REDIS_SEEN_PREFIX",
    "REDIS_SESSION_PREFIX",
    "REDIS_STREAM_KEY",
    "REDIS_TRENDING_KEY",
    "CatalogItemPayload",
    "ExportManifest",
    "ONNXExporter",
    "ParityReport",
    "export_torch_module_to_onnx",
    "item_id_to_point_id",
]


ONNX_OPSET = 18


def export_torch_module_to_onnx(
    model: torch.nn.Module,
    example_args: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
) -> None:
    """Export ``model`` with PyTorch's ``torch.export``-based (dynamo) ONNX exporter.

    Every input's first axis is exported as a dynamic batch dimension. Weights are stored
    inside the ``.onnx`` file (no external-data sidecar) so artifacts stay single-file.
    """
    batch = torch.export.Dim("batch")
    dynamic_shapes = tuple({0: batch} for _ in example_args)
    # The exporter logs one warning per torchvision op it can't register; irrelevant here
    registration_logger = logging.getLogger("torch.onnx._internal.exporter._registration")
    previous_level = registration_logger.level
    registration_logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            # All inputs share the one "batch" axis on purpose; the exporter notes it redundantly
            warnings.filterwarnings("ignore", message=r".*shares the same shape constraints.*")
            program = torch.onnx.export(
                model,
                example_args,
                dynamo=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=dynamic_shapes,
                opset_version=ONNX_OPSET,
                optimize=True,
                verbose=False,
            )
            if program is None:  # pragma: no cover - only when a destination path is passed
                raise RuntimeError("torch.onnx.export(dynamo=True) returned no ONNXProgram")
            program.save(str(output_path), external_data=False)
    finally:
        registration_logger.setLevel(previous_level)


class ONNXExporter:
    """Exports UserTower and LightGBMRanker to ONNX with strict < 1e-5 parity enforcement."""

    def __init__(self, tolerance: float = 1e-5) -> None:
        self.tolerance = tolerance

    def export_user_encoder(
        self,
        user_tower: UserTower,
        output_path: str | Path,
        *,
        verify_samples: int = 32,
        seed: int = 42,
    ) -> ParityReport:
        """Export PyTorch UserTower to ONNX and assert < tolerance drift vs native PyTorch."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        model = user_tower.cpu().eval()
        content_dim = model.config.content_dim
        vae_dim = model.config.vae_dim

        dummy_mean = torch.zeros((2, content_dim), dtype=torch.float32)
        dummy_last = torch.zeros((2, content_dim), dtype=torch.float32)
        dummy_stats = torch.zeros((2, USER_STATS_DIM), dtype=torch.float32)
        dummy_vae = torch.zeros((2, vae_dim), dtype=torch.float32)

        export_torch_module_to_onnx(
            model,
            (dummy_mean, dummy_last, dummy_stats, dummy_vae),
            out,
            input_names=["session_mean_emb", "session_last_emb", "user_stats", "vae_latent"],
            output_names=["user_embedding"],
        )

        onnx_model = onnx.load(str(out))
        onnx.checker.check_model(onnx_model)

        # Verify parity across random warm batches + cold-start zero row
        rng = np.random.default_rng(seed)
        s_mean = rng.normal(0.0, 0.5, size=(verify_samples, content_dim)).astype(np.float32)
        s_last = rng.normal(0.0, 0.5, size=(verify_samples, content_dim)).astype(np.float32)
        u_stats = rng.uniform(0.0, 4.0, size=(verify_samples, USER_STATS_DIM)).astype(np.float32)
        u_vae = rng.normal(0.0, 0.5, size=(verify_samples, vae_dim)).astype(np.float32)
        # First row tests exact cold-start zero history
        s_mean[0] = 0.0
        s_last[0] = 0.0
        u_stats[0] = 0.0
        u_vae[0] = 0.0

        with torch.no_grad():
            native_out = (
                model(
                    torch.from_numpy(s_mean),
                    torch.from_numpy(s_last),
                    torch.from_numpy(u_stats),
                    torch.from_numpy(u_vae),
                )
                .numpy()
                .astype(np.float32)
            )

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        ort_out = np.asarray(
            sess.run(
                None,
                {
                    "session_mean_emb": s_mean,
                    "session_last_emb": s_last,
                    "user_stats": u_stats,
                    "vae_latent": u_vae,
                },
            )[0],
            dtype=np.float32,
        )

        diffs = np.abs(native_out - ort_out)
        max_diff = float(diffs.max())
        mean_diff = float(diffs.mean())
        passed = max_diff < self.tolerance

        report = ParityReport(
            model_name="user_encoder",
            max_abs_diff=max_diff,
            mean_abs_diff=mean_diff,
            tolerance=self.tolerance,
            passed=passed,
            num_samples=verify_samples,
        )
        if not passed:
            raise AssertionError(
                f"UserTower ONNX parity failed: max_abs_diff={max_diff:.2e} >= {self.tolerance:.2e}"
            )
        return report

    def export_vae_encoder(
        self,
        vae: ContentVAE,
        output_path: str | Path,
        *,
        verify_samples: int = 32,
        seed: int = 42,
    ) -> ParityReport:
        """Export the ContentVAE user encoder (interactions -> latent mean) with parity check."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        encoder = ContentVAEUserEncoder(vae.cpu().eval()).eval()
        num_items = vae.config.num_items

        export_torch_module_to_onnx(
            encoder,
            (torch.rand((2, num_items), dtype=torch.float32),),
            out,
            input_names=["interactions"],
            output_names=["vae_latent"],
        )
        onnx.checker.check_model(onnx.load(str(out)))

        # Sparse rows like real users (a handful of items with positive values), plus edge cases
        rng = np.random.default_rng(seed)
        x = np.zeros((verify_samples, num_items), dtype=np.float32)
        for row in range(verify_samples):
            n_hits = int(rng.integers(1, min(num_items, 40) + 1))
            cols = rng.choice(num_items, size=n_hits, replace=False)
            x[row, cols] = rng.uniform(0.5, 5.0, size=n_hits).astype(np.float32)
        x[0] = 0.0  # empty history must stay finite
        x[1] = 0.0
        x[1, 0] = 1.0  # single interaction

        with torch.no_grad():
            native = encoder(torch.from_numpy(x)).numpy().astype(np.float32)
            reference = vae.get_user_latents(torch.from_numpy(x))
        if not np.allclose(native, reference, atol=1e-6):
            raise AssertionError("ContentVAEUserEncoder disagrees with ContentVAE.get_user_latents")

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        ort_out = np.asarray(sess.run(None, {"interactions": x})[0], dtype=np.float32)

        diffs = np.abs(native - ort_out)
        max_diff = float(diffs.max())
        report = ParityReport(
            model_name="vae_encoder",
            max_abs_diff=max_diff,
            mean_abs_diff=float(diffs.mean()),
            tolerance=self.tolerance,
            passed=max_diff < self.tolerance,
            num_samples=verify_samples,
        )
        if not report.passed:
            raise AssertionError(
                f"ContentVAE encoder ONNX parity failed: "
                f"max_abs_diff={max_diff:.2e} >= {self.tolerance:.2e}"
            )
        return report

    def export_ranker(
        self,
        ranker: LightGBMRanker,
        output_path: str | Path,
        *,
        verify_features: np.ndarray | None = None,
        verify_samples: int = 500,
        seed: int = 42,
    ) -> ParityReport:
        """Export LightGBMRanker to ONNX via onnxmltools and assert < tolerance parity."""
        if ranker.model is None:
            raise RuntimeError("LightGBMRanker must be fitted before ONNX export")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        initial_types = [("features", FloatTensorType([None, NUM_RANKER_FEATURES]))]
        onnx_model = onnxmltools.convert_lightgbm(
            ranker.model,
            initial_types=initial_types,
            target_opset=15,
        )
        onnx.checker.check_model(onnx_model)
        onnx.save_model(onnx_model, str(out))

        if verify_features is not None:
            x_val = np.asarray(verify_features, dtype=np.float32)
        else:
            rng = np.random.default_rng(seed)
            x_val = rng.uniform(-1.0, 5.0, size=(verify_samples, NUM_RANKER_FEATURES)).astype(
                np.float32
            )

        native_scores = ranker.predict(x_val)

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        ort_raw = sess.run(None, {input_name: x_val})[0]
        ort_scores = np.asarray(ort_raw, dtype=np.float32).reshape(-1)

        diffs = np.abs(native_scores - ort_scores)
        max_diff = float(diffs.max())
        mean_diff = float(diffs.mean())
        passed = max_diff < self.tolerance

        report = ParityReport(
            model_name="lightgbm_ranker",
            max_abs_diff=max_diff,
            mean_abs_diff=mean_diff,
            tolerance=self.tolerance,
            passed=passed,
            num_samples=int(x_val.shape[0]),
        )
        if not passed:
            raise AssertionError(
                f"LightGBMRanker ONNX parity failed: "
                f"max_abs_diff={max_diff:.2e} >= {self.tolerance:.2e}"
            )
        return report

    def upsert_qdrant_items(
        self,
        client: QdrantClient,
        item_vectors: np.ndarray,
        payloads: list[CatalogItemPayload],
        *,
        collection_name: str = DEFAULT_QDRANT_COLLECTION,
        batch_size: int = 256,
    ) -> int:
        """Create/recreate the item collection (two_tower + collab vectors) and upsert items."""
        vecs = np.asarray(item_vectors, dtype=np.float32)
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qdrant_vectors_config(int(vecs.shape[1]), collab_dim(payloads)),
        )

        total = 0
        for points in iter_point_batches(vecs, payloads, batch_size=batch_size):
            client.upsert(collection_name=collection_name, points=points, wait=True)
            total += len(points)
        # Keyword index so `/recommend?category=` filters inside the ANN search
        with warnings.catch_warnings():
            # Embedded (local-mode) Qdrant warns that payload indexes are a no-op there
            warnings.simplefilter("ignore", UserWarning)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="category",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        return total

    def populate_redis_store(
        self,
        redis_client: Any,
        payloads: list[CatalogItemPayload],
        entity_sessions: dict[str, dict[str, Any]],
        *,
        trending_top_k: int = 100,
        batch_size: int = 500,
    ) -> dict[str, int]:
        """Batch-load item metadata, trending ZSET, and initial entity sessions into Redis."""
        # 1. Item metadata blobs + trending ZSET
        for start in range(0, len(payloads), batch_size):
            end = min(start + batch_size, len(payloads))
            pipe = redis_client.pipeline(transaction=False)
            for p in payloads[start:end]:
                item_doc = {
                    "item_id": p.item_id,
                    "title": p.title,
                    "category": p.category,
                    "popularity_score": round(float(p.popularity_score), 6),
                    "created_at": int(p.created_at),
                    "is_cold_item": bool(p.is_cold_item),
                    "content_embedding": p.content_embedding,
                    "vae_item_emb": p.vae_item_emb,
                }
                pipe.set(f"{REDIS_ITEM_PREFIX}{p.item_id}", json.dumps(item_doc))
            pipe.execute()

        # Pre-cache Top-K trending items for sub-millisecond cold-start / circuit-breaker fallback
        sorted_by_pop = sorted(payloads, key=lambda x: x.popularity_score, reverse=True)
        top_trending = sorted_by_pop[:trending_top_k]
        pipe = redis_client.pipeline(transaction=False)
        pipe.delete(REDIS_TRENDING_KEY)
        if top_trending:
            mapping = {p.item_id: float(p.popularity_score) + 1e-4 for p in top_trending}
            pipe.zadd(REDIS_TRENDING_KEY, mapping)
        pipe.execute()

        # 2. Initial entity sessions & seen windows
        ent_items = list(entity_sessions.items())
        for start in range(0, len(ent_items), batch_size):
            end = min(start + batch_size, len(ent_items))
            pipe = redis_client.pipeline(transaction=False)
            for entity_id, sess_doc in ent_items[start:end]:
                pipe.set(f"{REDIS_SESSION_PREFIX}{entity_id}", json.dumps(sess_doc))
                seen_ids = sess_doc.get("recent_item_ids", [])
                seen_key = f"{REDIS_SEEN_PREFIX}{entity_id}"
                pipe.delete(seen_key)
                if seen_ids:
                    pipe.rpush(seen_key, *seen_ids)
            pipe.execute()

        return {
            "items_loaded": len(payloads),
            "trending_loaded": len(top_trending),
            "sessions_loaded": len(entity_sessions),
        }
