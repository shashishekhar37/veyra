"""ONNX numerical parity (< 1e-5 drift) and store export tests for Milestone 2."""

from __future__ import annotations

from pathlib import Path

import fakeredis
import numpy as np
import onnxruntime as ort
import pytest
import torch
from qdrant_client import QdrantClient
from scipy import sparse

from veyra.data.download import prepare_synthetic_customer
from veyra.export.manifest import (
    QDRANT_COLLAB_VECTOR,
    QDRANT_TWO_TOWER_VECTOR,
    collab_user_vector,
)
from veyra.export.onnx_exporter import (
    DEFAULT_QDRANT_COLLECTION,
    REDIS_ITEM_PREFIX,
    REDIS_SESSION_PREFIX,
    REDIS_TRENDING_KEY,
    ONNXExporter,
)
from veyra.models.content_vae import ContentVAEConfig, ContentVAETrainer
from veyra.models.features import NUM_RANKER_FEATURES
from veyra.models.ranker import LightGBMRanker, RankerConfig
from veyra.models.two_tower import USER_STATS_DIM, TwoTowerConfig, UserTower
from veyra.train import run_training_pipeline


def test_user_tower_onnx_parity_across_batch_sizes(tmp_path: Path) -> None:
    cfg = TwoTowerConfig(content_dim=32, vae_dim=24, hidden_dim=64, output_dim=32)
    tower = UserTower(cfg).eval()
    exporter = ONNXExporter(tolerance=1e-5)

    onnx_path = tmp_path / "user_encoder.onnx"
    report = exporter.export_user_encoder(tower, onnx_path, verify_samples=32, seed=11)
    assert report.passed
    assert report.max_abs_diff < 1e-5

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    for batch_size in (1, 8, 64):
        s_mean = rng.normal(0.0, 1.0, size=(batch_size, 32)).astype(np.float32)
        s_last = rng.normal(0.0, 1.0, size=(batch_size, 32)).astype(np.float32)
        u_stats = rng.uniform(0.0, 3.0, size=(batch_size, USER_STATS_DIM)).astype(np.float32)
        u_vae = rng.normal(0.0, 1.0, size=(batch_size, 24)).astype(np.float32)

        with torch.no_grad():
            pt_out = tower(
                torch.from_numpy(s_mean),
                torch.from_numpy(s_last),
                torch.from_numpy(u_stats),
                torch.from_numpy(u_vae),
            ).numpy()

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
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        assert max_diff < 1e-5, f"Batch {batch_size} drift {max_diff:.2e} >= 1e-5"


def test_lightgbm_ranker_onnx_parity_500_candidates(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    num_groups = 40
    group_size = 25
    x = rng.normal(0.0, 1.0, size=(num_groups * group_size, NUM_RANKER_FEATURES)).astype(
        np.float32
    )
    # Synthetic relevance correlated with ann_score and vae_score
    signal = 1.5 * x[:, 0] + 0.8 * x[:, 3] + 0.3 * x[:, 4]
    y = (signal > np.percentile(signal, 80)).astype(np.int32)
    groups = [group_size] * num_groups

    ranker = LightGBMRanker(RankerConfig(n_estimators=50, num_leaves=15, random_state=99))
    ranker.fit(x, y, groups)

    test_candidates = rng.normal(0.0, 1.0, size=(500, NUM_RANKER_FEATURES)).astype(np.float32)
    exporter = ONNXExporter(tolerance=1e-5)
    report = exporter.export_ranker(
        ranker,
        tmp_path / "ranker.onnx",
        verify_features=test_candidates,
    )
    assert report.passed
    assert report.max_abs_diff < 1e-5


def test_content_vae_cold_item_scoring() -> None:
    rng = np.random.default_rng(42)
    num_users, num_items, content_dim = 60, 40, 16
    content = rng.normal(0.0, 1.0, size=(num_items, content_dim)).astype(np.float32)
    # Only first 32 items have training interactions; last 8 are strictly cold-start
    dense = np.zeros((num_users, num_items), dtype=np.float32)
    for u in range(num_users):
        chosen = rng.choice(32, size=6, replace=False)
        dense[u, chosen] = 1.0

    cfg = ContentVAEConfig(
        num_items=num_items,
        content_dim=content_dim,
        hidden_dim=32,
        latent_dim=16,
        epochs=5,
        seed=42,
    )
    model, whitener, summary = ContentVAETrainer(cfg).fit(sparse.csr_matrix(dense), content)
    assert summary.num_users == num_users

    user_latents = model.get_user_latents(torch.from_numpy(dense[:5]))
    cold_whitened = whitener.transform(content[32:])
    cold_scores = model.score_cold_items(user_latents, cold_whitened)
    assert cold_scores.shape == (5, 8)
    assert np.isfinite(cold_scores).all()
    assert float(np.std(cold_scores)) > 1e-4


def test_end_to_end_train_export_and_store_sync(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"

    prepare_synthetic_customer(
        data_dir,
        num_entities=120,
        num_items=90,
        num_events=1800,
        embedding_dim=32,
        cold_item_fraction=0.15,
        seed=17,
    )

    qdrant = QdrantClient(":memory:")
    fake_redis = fakeredis.FakeRedis(decode_responses=True)

    result = run_training_pipeline(
        data_dir,
        art_dir,
        vae_epochs=4,
        two_tower_epochs=3,
        ranker_estimators=30,
        latent_dim=24,
        qdrant_client=qdrant,
        redis_client=fake_redis,
        seed=17,
    )

    assert result.export_manifest.user_encoder_parity.max_abs_diff < 1e-5
    assert result.export_manifest.ranker_parity.max_abs_diff < 1e-5
    assert (art_dir / "user_encoder.onnx").exists()
    assert (art_dir / "ranker.onnx").exists()

    # Verify Qdrant collection has all items and responds to ANN queries
    col_info = qdrant.get_collection(DEFAULT_QDRANT_COLLECTION)
    assert col_info.points_count == 90
    hits = qdrant.query_points(
        collection_name=DEFAULT_QDRANT_COLLECTION,
        query=result.item_vectors[0].tolist(),
        using=QDRANT_TWO_TOWER_VECTOR,
        limit=10,
    ).points
    assert len(hits) == 10

    # The collab vector reproduces the ContentVAE score: latent . item_emb + item_bias
    sess = next(s for s in result.entity_sessions.values() if any(s["vae_latent"]))
    latent = np.asarray(sess["vae_latent"], dtype=np.float32)
    collab_hits = qdrant.query_points(
        collection_name=DEFAULT_QDRANT_COLLECTION,
        query=collab_user_vector(latent).tolist(),
        using=QDRANT_COLLAB_VECTOR,
        limit=90,
        with_payload=True,
    ).points
    by_id = {p.item_id: p for p in result.item_payloads}
    for hit in collab_hits[:5]:
        item = by_id[hit.payload["item_id"]]
        expected = float(np.dot(latent, item.vae_item_emb) + item.vae_item_bias)
        assert hit.score == pytest.approx(expected, abs=1e-4)

    # Verify Redis metadata, trending ZSET, and entity session windows
    assert fake_redis.zcard(REDIS_TRENDING_KEY) > 0
    sample_item = result.item_payloads[0].item_id
    assert fake_redis.get(f"{REDIS_ITEM_PREFIX}{sample_item}") is not None
    sample_entity = next(iter(result.entity_sessions.keys()))
    assert fake_redis.get(f"{REDIS_SESSION_PREFIX}{sample_entity}") is not None


def test_content_vae_user_encoder_onnx_parity_across_batch_sizes(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    num_items, content_dim = 300, 16
    cfg = ContentVAEConfig(
        num_items=num_items, content_dim=content_dim, hidden_dim=32, latent_dim=16, epochs=1
    )
    dense = (rng.random((40, num_items)) < 0.05).astype(np.float32) * 4.0
    dense[:, 0] = 1.0  # every training user has at least one interaction
    content = rng.normal(size=(num_items, content_dim)).astype(np.float32)
    model, _, _ = ContentVAETrainer(cfg).fit(sparse.csr_matrix(dense), content)

    out = tmp_path / "vae_encoder.onnx"
    report = ONNXExporter(tolerance=1e-5).export_vae_encoder(model, out)
    assert report.passed and report.max_abs_diff < 1e-5

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for batch_size in (1, 7, 64):
        x = (rng.random((batch_size, num_items)) < 0.03).astype(np.float32) * 3.0
        native = model.get_user_latents(torch.from_numpy(x))
        onnx_out = np.asarray(sess.run(None, {"interactions": x})[0])
        assert onnx_out.shape == (batch_size, 16)
        assert float(np.abs(native - onnx_out).max()) < 1e-5


def test_ranker_threshold_snapping_keeps_native_predictions_and_fixes_onnx(
    tmp_path: Path,
) -> None:
    """Features on a coarse grid land exactly on split midpoints after float32 rounding."""
    import lightgbm as lgb

    from veyra.models.ranker import snap_thresholds_to_float32

    rng = np.random.default_rng(11)
    n_groups, group_size = 120, 30
    # Discrete, popularity-like values (log1p(count)/max): many ties near thresholds
    counts = rng.integers(0, 400, size=(n_groups * group_size, NUM_RANKER_FEATURES))
    x = (np.log1p(counts) / np.log1p(400)).astype(np.float32)
    y = (x[:, 0] + 0.3 * x[:, 4] + rng.normal(0, 0.05, len(x)) > 0.9).astype(np.int32)
    groups = [group_size] * n_groups

    raw = lgb.LGBMRanker(objective="lambdarank", n_estimators=60, verbose=-1, random_state=1)
    raw.fit(x, y, group=groups)
    before = raw.booster_.predict(x)
    snapped = lgb.Booster(model_str=snap_thresholds_to_float32(raw.booster_.model_to_string()))
    assert np.array_equal(snapped.predict(x), before)  # identical decisions for float32 inputs

    ranker = LightGBMRanker(RankerConfig(n_estimators=60, random_state=1))
    ranker.fit(x, y, groups)
    report = ONNXExporter(tolerance=1e-5).export_ranker(
        ranker, tmp_path / "ranker.onnx", verify_features=x
    )
    assert report.passed and report.max_abs_diff < 1e-5
