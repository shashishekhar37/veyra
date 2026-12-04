"""Offline accuracy (Cold-Start & Warm-Start) and online CPU latency benchmark suite."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import fakeredis.aioredis as fake_aioredis
import httpx
import numpy as np
import onnxruntime as ort
import polars as pl
import torch
from qdrant_client import AsyncQdrantClient

from services.api.config import APISettings
from services.api.main import create_app
from veyra.data.contract import (
    ENTITIES_FILE,
    ITEMS_FILE,
    TEST_FILE,
    TRAIN_FILE,
    DatasetManifest,
)
from veyra.data.download import prepare_synthetic_customer
from veyra.evaluation.metrics import EvaluationReport, evaluate_recommendations
from veyra.export.manifest import collab_item_vectors, collab_user_vector
from veyra.models.content_vae import ContentVAEConfig, ContentVAETrainer
from veyra.models.features import blend_cold_item_order, build_ranker_features
from veyra.train import _build_interaction_matrix, run_training_pipeline

#: Veyra with cold items reordered by ``blend_cold_item_order`` (serving's
#: ``VEYRA_COLD_COLLAB_WEIGHT``); "Veyra (ONNX)" is the ranker's own order (weight 0)
COLD_BLEND_MODELS: dict[str, float] = {
    "Veyra, cold weight 0.5": 0.5,
    "Veyra, cold weight 1": 1.0,
}


def _top_k_indices(scores: np.ndarray, k: int, exclude: set[int] | None = None) -> list[int]:
    s = scores.copy()
    if exclude:
        for idx in exclude:
            if 0 <= idx < s.shape[0]:
                s[idx] = -np.inf
    k_eff = min(k, s.shape[0])
    top = np.argpartition(-s, k_eff - 1)[:k_eff]
    top = top[np.argsort(-s[top])]
    return [int(i) for i in top]


def _per_user_ndcg_recall(
    recs: dict[str, list[str]], truth: dict[str, set[str]], k: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Per-user NDCG@k and Recall@k, matching ``veyra.evaluation.metrics`` definitions."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs: list[float] = []
    recalls: list[float] = []
    for eid, gt in truth.items():
        if not gt or eid not in recs:
            continue
        hits = np.asarray([1.0 if iid in gt else 0.0 for iid in recs[eid][:k]])
        dcg = float((hits * discounts[: hits.size]).sum())
        idcg = float(discounts[: min(len(gt), k)].sum())
        ndcgs.append(dcg / idcg)
        recalls.append(float(hits.sum()) / len(gt))
    return np.asarray(ndcgs), np.asarray(recalls)


def _bootstrap_ci(
    values: np.ndarray, *, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval of the mean over users."""
    if values.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _run_offline_accuracy_benchmark(
    data_dir: Path,
    artifacts_dir: Path,
    *,
    max_eval_entities: int = 0,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compare baselines and Veyra on the strict temporal test split.

    ``max_eval_entities=0`` evaluates every test entity; a positive value samples that many.
    """
    manifest = DatasetManifest.load(data_dir / "manifest.json")
    entities_df = pl.read_parquet(data_dir / ENTITIES_FILE)
    items_df = pl.read_parquet(data_dir / ITEMS_FILE)
    train_df = pl.read_parquet(data_dir / TRAIN_FILE)
    test_df = pl.read_parquet(data_dir / TEST_FILE)

    cold_slices = json.loads((data_dir / "cold_slices.json").read_text(encoding="utf-8"))
    cold_test_items = set(cold_slices["cold_test_items"])

    entity_ids = entities_df["entity_id"].to_list()
    item_ids = items_df["item_id"].to_list()
    entity_to_idx = {eid: i for i, eid in enumerate(entity_ids)}
    item_to_idx = {iid: i for i, iid in enumerate(item_ids)}

    content_embs = np.asarray(items_df["content_embedding"].to_list(), dtype=np.float32)
    item_pop = items_df["popularity_score"].to_numpy().astype(np.float32)
    item_created = items_df["created_at"].to_numpy().astype(np.int64)
    item_categories = items_df["category"].to_list()

    train_mat = _build_interaction_matrix(train_df, entity_to_idx, item_to_idx)
    warm_item_mask = np.asarray(train_mat.getnnz(axis=0)) > 0
    is_cold_item = (~warm_item_mask).astype(np.float32)
    ref_ts = int(manifest.train_max_timestamp or 1_700_000_000)
    item_age_days = np.maximum(0.0, (ref_ts - item_created) / 86_400.0).astype(np.float32)

    # Train collaborative-only Mult-VAE ablation vs ContentVAE (whitened residual)
    mult_vae_cfg = ContentVAEConfig(
        num_items=len(item_ids),
        content_dim=manifest.embedding_dim,
        latent_dim=64,
        epochs=10,
        use_content_residual=False,
        seed=seed,
    )
    mult_vae, _, _ = ContentVAETrainer(mult_vae_cfg).fit(train_mat, content_embs)

    content_vae_cfg = ContentVAEConfig(
        num_items=len(item_ids),
        content_dim=manifest.embedding_dim,
        latent_dim=64,
        epochs=10,
        use_content_residual=True,
        seed=seed,
    )
    content_vae, _, _ = ContentVAETrainer(content_vae_cfg).fit(train_mat, content_embs)

    # Load Veyra exported ONNX models + item vectors for exact zero-skew evaluation
    user_enc_sess = ort.InferenceSession(
        str(artifacts_dir / "user_encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    ranker_sess = ort.InferenceSession(
        str(artifacts_dir / "ranker.onnx"), providers=["CPUExecutionProvider"]
    )
    ranker_in = ranker_sess.get_inputs()[0].name
    item_vectors = np.load(artifacts_dir / "item_vectors.npy").astype(np.float32)
    raw_payloads = json.loads((artifacts_dir / "item_payloads.json").read_text(encoding="utf-8"))
    item_vae_embs = np.asarray([p["vae_item_emb"] for p in raw_payloads], dtype=np.float32)
    collab_vecs = collab_item_vectors(
        item_vae_embs,
        np.asarray([p.get("vae_item_bias", 0.0) for p in raw_payloads], dtype=np.float32),
    )
    entity_sessions: dict[str, dict[str, Any]] = json.loads(
        (artifacts_dir / "entity_sessions.json").read_text(encoding="utf-8")
    )

    # Build ground truth for Warm-Start slice and Cold-Start-Item slice
    warm_truth: dict[str, set[str]] = defaultdict(set)
    cold_truth: dict[str, set[str]] = defaultdict(set)
    for eid, iid in zip(test_df["entity_id"].to_list(), test_df["item_id"].to_list(), strict=True):
        if iid in cold_test_items:
            cold_truth[eid].add(iid)
        else:
            warm_truth[eid].add(iid)

    rng = np.random.default_rng(seed)
    eval_entities = sorted(set(warm_truth.keys()) | set(cold_truth.keys()))
    if 0 < max_eval_entities < len(eval_entities):
        eval_entities = sorted(
            rng.choice(eval_entities, size=max_eval_entities, replace=False).tolist()
        )

    # Precompute latent representations for evaluated entities
    eval_u_indices = [entity_to_idx[eid] for eid in eval_entities]
    eval_dense = torch.from_numpy(train_mat[eval_u_indices].toarray().astype(np.float32))
    mult_u_latents = mult_vae.get_user_latents(eval_dense)
    mult_i_embs = mult_vae.get_item_representations(warm_item_mask=warm_item_mask)
    mult_bias = mult_vae.item_bias.detach().cpu().numpy().astype(np.float32)

    cvae_u_latents = content_vae.get_user_latents(eval_dense)
    cvae_i_embs = content_vae.get_item_representations(warm_item_mask=warm_item_mask)
    cvae_bias = content_vae.item_bias.detach().cpu().numpy().astype(np.float32)

    pop_scores_base = np.asarray(train_mat.getnnz(axis=0), dtype=np.float32)
    # Cold-item mask indices for cold-start item ranking slice
    cold_idx_mask = np.asarray([iid in cold_test_items for iid in item_ids], dtype=bool)
    non_cold_indices = set(np.flatnonzero(~cold_idx_mask).tolist())

    # Content-KNN: cosine between a user's mean train-item content embedding and each item.
    # A plain content baseline: the bar any content-aware cold-start model has to clear.
    content_norm = content_embs / np.maximum(
        np.linalg.norm(content_embs, axis=1, keepdims=True), 1e-8
    )

    models = (
        "Popularity",
        "Content-KNN",
        "Mult-VAE",
        "ContentVAE",
        "Two-Tower (ANN only)",
        "Veyra (ONNX)",
        *COLD_BLEND_MODELS,
    )
    warm_recs: dict[str, dict[str, list[str]]] = {m: {} for m in models}
    cold_recs: dict[str, dict[str, list[str]]] = {m: {} for m in models}

    for row_i, eid in enumerate(eval_entities):
        u_idx = eval_u_indices[row_i]
        seen_train = set(train_mat[u_idx].indices.tolist())

        # 1. Popularity scores
        sc_pop = pop_scores_base

        # 1b. Content-KNN scores
        if seen_train:
            profile = content_norm[sorted(seen_train)].mean(axis=0)
            sc_knn = content_norm @ (profile / max(float(np.linalg.norm(profile)), 1e-8))
        else:
            sc_knn = np.zeros(len(item_ids), dtype=np.float32)

        # 2. Mult-VAE scores (collaborative only)
        sc_mult = mult_i_embs @ mult_u_latents[row_i] + mult_bias

        # 3. ContentVAE scores (whitened residual content-aware)
        sc_cvae = cvae_i_embs @ cvae_u_latents[row_i] + cvae_bias
        # For cold-start users with zero train interactions, fall back to content mean if any
        if not seen_train:
            sc_cvae = sc_cvae + 0.05 * item_pop

        # 4. Veyra Full Stack (ONNX User Encoder -> Top-500 ANN -> LightGBM ONNX Ranker)
        sess = entity_sessions.get(eid)
        if sess:
            s_mean = np.asarray(sess["session_mean_emb"], dtype=np.float32)
            s_last = np.asarray(sess["session_last_emb"], dtype=np.float32)
            u_vae = np.asarray(sess["vae_latent"], dtype=np.float32)
            sess_len = int(sess["session_len"])
            mean_val = float(sess["mean_event_val"])
            cat_counts: dict[str, int] = sess.get("category_counts", {})
            has_hist = 1.0 if sess_len > 0 else 0.0
        else:
            s_mean = np.zeros(manifest.embedding_dim, dtype=np.float32)
            s_last = np.zeros(manifest.embedding_dim, dtype=np.float32)
            u_vae = np.zeros(item_vae_embs.shape[1], dtype=np.float32)
            sess_len = 0
            mean_val = 0.0
            cat_counts = {}
            has_hist = 0.0

        u_stats = np.asarray([[np.log1p(sess_len), mean_val, np.log1p(24.0), has_hist]], np.float32)
        u_vec = np.asarray(
            user_enc_sess.run(
                None,
                {
                    "session_mean_emb": s_mean[None, :],
                    "session_last_emb": s_last[None, :],
                    "user_stats": u_stats,
                    "vae_latent": u_vae[None, :],
                },
            )[0],
            dtype=np.float32,
        ).reshape(-1)
        ann_all = item_vectors @ u_vec

        # Warm evaluation: rank across full catalog excluding train seen items
        if eid in warm_truth:
            warm_recs["Popularity"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_pop, 20, seen_train)
            ]
            warm_recs["Content-KNN"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_knn, 20, seen_train)
            ]
            warm_recs["Mult-VAE"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_mult, 20, seen_train)
            ]
            warm_recs["ContentVAE"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_cvae, 20, seen_train)
            ]

            cand_idx = _top_k_indices(ann_all, min(500, len(item_ids)), seen_train)
            warm_recs["Two-Tower (ANN only)"][eid] = [item_ids[i] for i in cand_idx[:20]]
            # Serving retrieves from both Qdrant vectors: two-tower and ContentVAE "collab"
            collab_scores = collab_vecs @ collab_user_vector(u_vae)
            collab_idx = _top_k_indices(collab_scores, min(500, len(item_ids)), seen_train)
            union = np.union1d(cand_idx, collab_idx).astype(np.int64)
            cand_arr = union[np.argsort(-ann_all[union], kind="stable")]
            feats = build_ranker_features(
                ann_scores=ann_all[cand_arr],
                item_content_embs=content_embs[cand_arr],
                item_vae_embs=item_vae_embs[cand_arr],
                item_popularity=item_pop[cand_arr],
                item_age_days=item_age_days[cand_arr],
                item_categories=[item_categories[i] for i in cand_arr],
                is_cold_item=is_cold_item[cand_arr],
                session_mean_emb=s_mean,
                session_last_emb=s_last,
                user_vae_latent=u_vae,
                user_session_len=sess_len,
                user_mean_event_val=mean_val,
                recency_hours=24.0,
                session_category_counts=cat_counts,
            )
            r_scores = np.asarray(
                ranker_sess.run(None, {ranker_in: feats})[0], dtype=np.float32
            ).reshape(-1)
            top_local = np.argsort(-r_scores)[:20]
            warm_recs["Veyra (ONNX)"][eid] = [item_ids[int(cand_arr[j])] for j in top_local]
            for name, weight in COLD_BLEND_MODELS.items():
                blended = blend_cold_item_order(
                    r_scores, is_cold_item[cand_arr], collab_scores[cand_arr], weight
                )
                top_b = np.argsort(-blended)[:20]
                warm_recs[name][eid] = [item_ids[int(cand_arr[j])] for j in top_b]

        # Cold-start item evaluation: rank strictly unseen catalog items (zero train interactions)
        if eid in cold_truth and cold_idx_mask.any():
            cold_recs["Popularity"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_pop, 20, non_cold_indices)
            ]
            cold_recs["Content-KNN"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_knn, 20, non_cold_indices)
            ]
            cold_recs["Mult-VAE"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_mult, 20, non_cold_indices)
            ]
            cold_recs["ContentVAE"][eid] = [
                item_ids[i] for i in _top_k_indices(sc_cvae, 20, non_cold_indices)
            ]
            # Veyra on cold items mirrors serving: union of the two-tower and ContentVAE
            # "collab" top-500 (both restricted to cold items), then the LightGBM ONNX ranker
            n_cold_k = min(500, int(cold_idx_mask.sum()))
            cold_cand_idx = _top_k_indices(ann_all, n_cold_k, non_cold_indices)
            cold_recs["Two-Tower (ANN only)"][eid] = [item_ids[i] for i in cold_cand_idx[:20]]
            cold_collab_scores = collab_vecs @ collab_user_vector(u_vae)
            cold_collab_idx = _top_k_indices(cold_collab_scores, n_cold_k, non_cold_indices)
            cold_union = np.union1d(cold_cand_idx, cold_collab_idx).astype(np.int64)
            cold_arr = cold_union[np.argsort(-ann_all[cold_union], kind="stable")]
            cold_feats = build_ranker_features(
                ann_scores=ann_all[cold_arr],
                item_content_embs=content_embs[cold_arr],
                item_vae_embs=item_vae_embs[cold_arr],
                item_popularity=item_pop[cold_arr],
                item_age_days=item_age_days[cold_arr],
                item_categories=[item_categories[i] for i in cold_arr],
                is_cold_item=is_cold_item[cold_arr],
                session_mean_emb=s_mean,
                session_last_emb=s_last,
                user_vae_latent=u_vae,
                user_session_len=sess_len,
                user_mean_event_val=mean_val,
                recency_hours=24.0,
                session_category_counts=cat_counts,
            )
            cold_r_scores = np.asarray(
                ranker_sess.run(None, {ranker_in: cold_feats})[0], np.float32
            ).reshape(-1)
            cold_top = np.argsort(-cold_r_scores)[:20]
            cold_recs["Veyra (ONNX)"][eid] = [item_ids[int(cold_arr[j])] for j in cold_top]
            for name, weight in COLD_BLEND_MODELS.items():
                blended = blend_cold_item_order(
                    cold_r_scores, is_cold_item[cold_arr], cold_collab_scores[cold_arr], weight
                )
                top_b = np.argsort(-blended)[:20]
                cold_recs[name][eid] = [item_ids[int(cold_arr[j])] for j in top_b]

    results: dict[str, dict[str, Any]] = {"warm_start": {}, "cold_start": {}}
    n_cold_catalog = max(1, len(cold_test_items))
    for m in models:
        warm_rep: EvaluationReport = evaluate_recommendations(
            warm_recs[m], warm_truth, total_catalog_size=len(item_ids)
        )
        cold_rep: EvaluationReport = evaluate_recommendations(
            cold_recs[m], cold_truth, total_catalog_size=n_cold_catalog
        )
        results["warm_start"][m] = warm_rep.model_dump()
        results["cold_start"][m] = cold_rep.model_dump()
        for slice_name, recs, truth in (
            ("warm_start", warm_recs[m], warm_truth),
            ("cold_start", cold_recs[m], cold_truth),
        ):
            ndcg_u, recall_u = _per_user_ndcg_recall(recs, truth)
            report = results[slice_name][m]
            # Per-user values must reproduce the library's averages exactly
            assert ndcg_u.size == 0 or abs(ndcg_u.mean() - report["ndcg_at_20"]) < 1e-4
            assert recall_u.size == 0 or abs(recall_u.mean() - report["recall_at_20"]) < 1e-4
            report["ndcg_at_20_ci95"] = _bootstrap_ci(ndcg_u, seed=seed)
            report["recall_at_20_ci95"] = _bootstrap_ci(recall_u, seed=seed)
    # Paired per-user comparison: does the ranker improve on its own retrieval input?
    for slice_name, recs_by_model, truth in (
        ("warm_start", warm_recs, warm_truth),
        ("cold_start", cold_recs, cold_truth),
    ):
        full, _ = _per_user_ndcg_recall(recs_by_model["Veyra (ONNX)"], truth)
        ann_only, _ = _per_user_ndcg_recall(recs_by_model["Two-Tower (ANN only)"], truth)
        diff = full - ann_only
        results[slice_name]["paired_ranker_vs_retrieval_ndcg_at_20"] = {
            "mean_diff": round(float(diff.mean()), 4) if diff.size else 0.0,
            "ci95": _bootstrap_ci(diff, seed=seed),
            "per_user_diff": [round(float(d), 4) for d in diff],
        }
    results["num_cold_items"] = {"count": len(cold_test_items)}
    return results


async def _run_latency_benchmark(
    artifacts_dir: Path,
    entity_ids: list[str],
    *,
    num_requests: int = 300,
    warmup: int = 30,
) -> dict[str, float]:
    fake_redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    settings = APISettings(
        artifacts_dir=artifacts_dir,
        use_local_stores=True,
        timeout_ms=50.0,
        stream_worker_enabled=False,
    )
    app = create_app(settings=settings, redis_client=fake_redis, qdrant_client=qdrant)

    latencies_e2e: list[float] = []
    engine_totals: list[float] = []
    stage_sums: dict[str, float] = defaultdict(float)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://bench") as client:
            # Warmup
            for i in range(warmup):
                eid = entity_ids[i % len(entity_ids)]
                await client.get(f"/recommend/{eid}?k=20&candidates=500&rank_top=50")

            # Timed requests
            for i in range(num_requests):
                eid = entity_ids[i % len(entity_ids)]
                t0 = time.perf_counter()
                resp = await client.get(f"/recommend/{eid}?k=20&candidates=500&rank_top=50")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert resp.status_code == 200
                body = resp.json()
                latencies_e2e.append(dt_ms)
                engine_totals.append(float(body["latency_ms"]))
                for k_name, v_ms in body["timings"].items():
                    stage_sums[k_name] += float(v_ms)

    await qdrant.close()
    await fake_redis.aclose()

    e2e_arr = np.asarray(latencies_e2e, dtype=np.float64)
    eng_arr = np.asarray(engine_totals, dtype=np.float64)
    return {
        "num_requests": float(num_requests),
        "p50_ms": round(float(np.percentile(eng_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(eng_arr, 95)), 2),
        "p99_ms": round(float(np.percentile(eng_arr, 99)), 2),
        "http_p50_ms": round(float(np.percentile(e2e_arr, 50)), 2),
        "http_p95_ms": round(float(np.percentile(e2e_arr, 95)), 2),
        "http_p99_ms": round(float(np.percentile(e2e_arr, 99)), 2),
        "avg_session_ms": round(stage_sums["session_ms"] / num_requests, 2),
        "avg_encode_ms": round(stage_sums["encode_ms"] / num_requests, 2),
        "avg_ann_ms": round(stage_sums["ann_ms"] / num_requests, 2),
        "avg_enrich_ms": round(stage_sums["enrich_ms"] / num_requests, 2),
        "avg_rank_ms": round(stage_sums["rank_ms"] / num_requests, 2),
        "avg_rerank_ms": round(stage_sums["rerank_ms"] / num_requests, 2),
    }


def _format_markdown_table(title: str, rows: dict[str, dict[str, Any]]) -> str:
    lines = [
        f"### {title}",
        "| Model | NDCG@10 | NDCG@20 (95% CI) | Recall@20 | MRR@20 | Coverage@20 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    users = next(iter(rows.values()))["num_evaluated_entities"] if rows else 0
    for model_name, metrics in rows.items():
        if "ndcg_at_20_ci95" not in metrics:
            continue
        lo, hi = metrics["ndcg_at_20_ci95"]
        lines.append(
            f"| **{model_name}** | {metrics['ndcg_at_10']:.4f} | "
            f"{metrics['ndcg_at_20']:.4f} ({lo:.3f}–{hi:.3f}) | "
            f"{metrics['recall_at_20']:.4f} | {metrics['mrr_at_20']:.4f} | "
            f"{metrics['coverage_at_20']:.4f} |"
        )
    lines.append(f"\n_{users} evaluated users._")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run Veyra offline accuracy & CPU latency suite.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/benchmark"))
    parser.add_argument("--output-json", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--num-requests", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-eval-entities",
        type=int,
        default=0,
        help="Evaluate at most this many test users (0 = all).",
    )
    parser.add_argument(
        "--ranker-cold-group-rate",
        type=float,
        default=0.5,
        help="Share of users given an extra all-simulated-cold ranker training group.",
    )
    parser.add_argument(
        "--ranker-cold-item-rate",
        type=float,
        default=0.1,
        help="Share of candidates shown as cold in regular ranker training groups.",
    )
    parser.add_argument(
        "--ranker-cold-pool-fraction",
        type=float,
        default=0.1,
        help="Newest share of items used for all-cold ranker training groups (1.0 = all items).",
    )
    parser.add_argument(
        "--no-ranker-monotone",
        action="store_true",
        help="Train the ranker without monotone constraints on similarity features (ablation).",
    )
    args = parser.parse_args(argv)

    if not (args.data_dir / "manifest.json").exists():
        print(f"[benchmark] Generating synthetic-customer benchmark dataset in {args.data_dir}...")
        prepare_synthetic_customer(
            args.data_dir,
            num_entities=1500,
            num_items=1000,
            num_events=45_000,
            embedding_dim=64,
            cold_item_fraction=0.14,
            cold_entity_fraction=0.08,
            seed=args.seed,
        )

    print(f"[benchmark] Training & exporting Veyra ONNX stack -> {args.artifacts_dir}...")
    train_res = run_training_pipeline(
        args.data_dir,
        args.artifacts_dir,
        vae_epochs=10,
        two_tower_epochs=6,
        ranker_estimators=60,
        ranker_cold_group_rate=args.ranker_cold_group_rate,
        ranker_cold_item_rate=args.ranker_cold_item_rate,
        ranker_cold_pool_fraction=args.ranker_cold_pool_fraction,
        ranker_monotone=not args.no_ranker_monotone,
        latent_dim=64,
        seed=args.seed,
    )

    print("[benchmark] Running offline Warm-Start & Cold-Start accuracy comparison...")
    accuracy = _run_offline_accuracy_benchmark(
        args.data_dir,
        args.artifacts_dir,
        max_eval_entities=args.max_eval_entities,
        seed=args.seed,
    )

    entities_df = pl.read_parquet(args.data_dir / ENTITIES_FILE)
    entity_ids = entities_df["entity_id"].to_list()[:100]

    print(f"[benchmark] Running online CPU latency benchmark ({args.num_requests} requests)...")
    latency = asyncio.run(
        _run_latency_benchmark(args.artifacts_dir, entity_ids, num_requests=args.num_requests)
    )

    output = {
        "dataset": DatasetManifest.load(args.data_dir / "manifest.json").model_dump(),
        "onnx_parity": {
            "user_encoder_max_abs_diff": train_res.export_manifest.user_encoder_parity.max_abs_diff,
            "ranker_max_abs_diff": train_res.export_manifest.ranker_parity.max_abs_diff,
            "vae_encoder_max_abs_diff": (
                train_res.export_manifest.vae_encoder_parity.max_abs_diff
                if train_res.export_manifest.vae_encoder_parity
                else None
            ),
        },
        "seed": args.seed,
        "ranker_cold_group_rate": args.ranker_cold_group_rate,
        "ranker_cold_item_rate": args.ranker_cold_item_rate,
        "ranker_cold_pool_fraction": args.ranker_cold_pool_fraction,
        "ranker_monotone": not args.no_ranker_monotone,
        "latency_note": "In-process FakeRedis and in-memory Qdrant; excludes network round-trips.",
        "accuracy": accuracy,
        "latency": latency,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")

    warm_md = _format_markdown_table(
        "Warm-Start Accuracy (Strict Temporal Split)", accuracy["warm_start"]
    )
    cold_md = _format_markdown_table(
        "Cold-Start Item Accuracy (Zero Train Interactions)", accuracy["cold_start"]
    )
    print("\n" + warm_md)
    print("\n" + cold_md)
    for slice_name in ("warm_start", "cold_start"):
        paired = accuracy[slice_name]["paired_ranker_vs_retrieval_ndcg_at_20"]
        lo, hi = paired["ci95"]
        print(
            f"Ranker vs retrieval alone ({slice_name}): NDCG@20 {paired['mean_diff']:+.4f} "
            f"(95% CI {lo:+.3f} to {hi:+.3f})"
        )
    print(
        "\n### Online CPU Serving Latency (Top-500 ANN -> Top-50 LightGBM ONNX -> Top-20 MMR)\n"
        "| Metric | Engine (ms) | Full HTTP ASGI (ms) |\n"
        "| :--- | ---: | ---: |\n"
        f"| **P50** | {latency['p50_ms']:.2f} | {latency['http_p50_ms']:.2f} |\n"
        f"| **P95** | {latency['p95_ms']:.2f} | {latency['http_p95_ms']:.2f} |\n"
        f"| **P99** | {latency['p99_ms']:.2f} | {latency['http_p99_ms']:.2f} |\n"
    )
    print(f"[benchmark] Saved full report -> {args.output_json}")
    return output


if __name__ == "__main__":
    main()
