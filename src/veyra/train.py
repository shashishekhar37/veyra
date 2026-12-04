"""End-to-end offline training & zero-skew ONNX export pipeline."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import redis
import torch
from qdrant_client import QdrantClient
from scipy import sparse

from veyra.data.contract import (
    ENTITIES_FILE,
    ITEMS_FILE,
    TRAIN_FILE,
    VAL_FILE,
    DatasetManifest,
)
from veyra.export.manifest import collab_item_vectors, collab_user_vector
from veyra.export.onnx_exporter import (
    DEFAULT_QDRANT_COLLECTION,
    CatalogItemPayload,
    ExportManifest,
    ONNXExporter,
)
from veyra.models.content_vae import ContentVAEConfig, ContentVAETrainer
from veyra.models.features import build_ranker_features
from veyra.models.ranker import LightGBMRanker, RankerConfig
from veyra.models.two_tower import TwoTowerBatchData, TwoTowerConfig, TwoTowerTrainer


@dataclass
class TrainingArtifacts:
    """In-memory and on-disk summary returned by ``run_training_pipeline``."""

    artifacts_dir: Path
    export_manifest: ExportManifest
    item_vectors: np.ndarray
    item_payloads: list[CatalogItemPayload]
    entity_sessions: dict[str, dict[str, Any]]
    elapsed_seconds: float


def _build_interaction_matrix(
    train_df: pl.DataFrame,
    entity_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
) -> sparse.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for eid, iid, val in zip(
        train_df["entity_id"].to_list(),
        train_df["item_id"].to_list(),
        train_df["event_value"].to_list(),
        strict=True,
    ):
        u_idx = entity_to_idx.get(eid)
        i_idx = item_to_idx.get(iid)
        if u_idx is not None and i_idx is not None:
            rows.append(u_idx)
            cols.append(i_idx)
            vals.append(float(val))
    mat = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(len(entity_to_idx), len(item_to_idx)),
        dtype=np.float32,
    )
    mat.sum_duplicates()
    return mat


def _build_chronological_two_tower_data(
    train_df: pl.DataFrame,
    entity_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    content_embs: np.ndarray,
    item_stats: np.ndarray,
    user_vae_latents: np.ndarray,
    item_vae_embs: np.ndarray,
    window_size: int = 20,
    max_samples: int = 50_000,
) -> tuple[TwoTowerBatchData, dict[str, dict[str, Any]]]:
    """Stream chronologically through train events to construct strictly leak-free sessions."""
    sorted_train = train_df.sort("timestamp")
    n_events = sorted_train.height
    stride = max(1, n_events // max_samples)

    content_dim = content_embs.shape[1]
    vae_dim = user_vae_latents.shape[1]

    hist_items: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=window_size))
    hist_vals: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window_size))
    hist_last_ts: dict[str, int] = {}

    s_means: list[np.ndarray] = []
    s_lasts: list[np.ndarray] = []
    u_stats_list: list[list[float]] = []
    u_vaes: list[np.ndarray] = []
    i_conts: list[np.ndarray] = []
    i_stats_list: list[np.ndarray] = []
    i_vaes: list[np.ndarray] = []

    zero_content = np.zeros(content_dim, dtype=np.float32)

    for step, (eid, iid, val, ts) in enumerate(
        zip(
            sorted_train["entity_id"].to_list(),
            sorted_train["item_id"].to_list(),
            sorted_train["event_value"].to_list(),
            sorted_train["timestamp"].to_list(),
            strict=True,
        )
    ):
        u_idx = entity_to_idx.get(eid)
        i_idx = item_to_idx.get(iid)
        if u_idx is None or i_idx is None:
            continue

        prev_items = hist_items[eid]
        prev_vals = hist_vals[eid]
        prev_ts = hist_last_ts.get(eid)

        if step % stride == 0:
            if prev_items:
                prev_idx_arr = np.fromiter(prev_items, dtype=np.int64)
                mean_emb = content_embs[prev_idx_arr].mean(axis=0).astype(np.float32)
                last_emb = content_embs[prev_items[-1]].astype(np.float32)
                mean_val = float(sum(prev_vals) / len(prev_vals))
                recency_hrs = max(0.0, (int(ts) - int(prev_ts)) / 3600.0) if prev_ts else 24.0
                has_hist = 1.0
            else:
                mean_emb = zero_content
                last_emb = zero_content
                mean_val = 0.0
                recency_hrs = 24.0
                has_hist = 0.0

            s_means.append(mean_emb)
            s_lasts.append(last_emb)
            u_stats_list.append(
                [
                    float(np.log1p(len(prev_items))),
                    mean_val,
                    float(np.log1p(recency_hrs)),
                    has_hist,
                ]
            )
            u_vaes.append(user_vae_latents[u_idx])
            i_conts.append(content_embs[i_idx])
            i_stats_list.append(item_stats[i_idx])
            i_vaes.append(item_vae_embs[i_idx])

        prev_items.append(i_idx)
        prev_vals.append(float(val))
        hist_last_ts[eid] = int(ts)

    batch_data = TwoTowerBatchData(
        session_mean_emb=np.asarray(s_means, dtype=np.float32),
        session_last_emb=np.asarray(s_lasts, dtype=np.float32),
        user_stats=np.asarray(u_stats_list, dtype=np.float32),
        vae_latent=np.asarray(u_vaes, dtype=np.float32).reshape(-1, vae_dim),
        item_content_emb=np.asarray(i_conts, dtype=np.float32),
        item_stats=np.asarray(i_stats_list, dtype=np.float32),
        vae_item_emb=np.asarray(i_vaes, dtype=np.float32).reshape(-1, vae_dim),
    )

    # Snapshot final end-of-train session state per entity for Redis serving bootstrap
    idx_to_item = {v: k for k, v in item_to_idx.items()}
    entity_sessions: dict[str, dict[str, Any]] = {}
    for eid, u_idx in entity_to_idx.items():
        items_q = hist_items.get(eid)
        vals_q = hist_vals.get(eid)
        if items_q:
            arr = np.fromiter(items_q, dtype=np.int64)
            mean_e = content_embs[arr].mean(axis=0).astype(np.float32)
            last_e = content_embs[items_q[-1]].astype(np.float32)
            recent_ids = [idx_to_item[i] for i in items_q]
            mean_v = float(sum(vals_q) / len(vals_q)) if vals_q else 1.0
            last_ts = int(hist_last_ts.get(eid, 0))
        else:
            mean_e = zero_content
            last_e = zero_content
            recent_ids = []
            mean_v = 0.0
            last_ts = 0

        entity_sessions[eid] = {
            "entity_id": eid,
            "recent_item_ids": recent_ids,
            "session_mean_emb": [round(float(x), 6) for x in mean_e],
            "session_last_emb": [round(float(x), 6) for x in last_e],
            "vae_latent": [round(float(x), 6) for x in user_vae_latents[u_idx]],
            "session_len": len(recent_ids),
            "mean_event_val": round(mean_v, 4),
            "last_timestamp": last_ts,
            "category_counts": {},
            # "offline": latent computed from the full training history (kept until retrain).
            # "live": no training history, so the stream worker recomputes it from live events.
            "vae_source": "offline" if items_q else "live",
            "live_item_values": {},
        }

    return batch_data, entity_sessions


def _top_unseen(scores: np.ndarray, k: int, seen: np.ndarray) -> np.ndarray:
    """Indices of the ``k`` highest scores, excluding ``seen`` (unordered)."""
    masked = scores.astype(np.float32, copy=True)
    if seen.size:
        masked[seen] = -np.inf
    k_eff = min(k, int(scores.shape[0]) - int(seen.size))
    if k_eff <= 0:
        return np.empty(0, dtype=np.int64)
    return np.argpartition(-masked, k_eff - 1)[:k_eff].astype(np.int64)


def _build_ranker_dataset(
    val_df: pl.DataFrame,
    entity_sessions: dict[str, dict[str, Any]],
    item_ids: list[str],
    item_to_idx: dict[str, int],
    item_vectors: np.ndarray,
    item_content_embs: np.ndarray,
    item_vae_embs: np.ndarray,
    item_pop: np.ndarray,
    item_age_days: np.ndarray,
    item_categories: list[str],
    is_cold_item: np.ndarray,
    user_tower: Any,
    *,
    cold_item_vectors: np.ndarray | None = None,
    cold_vae_embs: np.ndarray | None = None,
    cold_group_rate: float = 0.5,
    cold_item_rate: float = 0.1,
    cold_pool: np.ndarray | None = None,
    train_seen: dict[str, set[int]] | None = None,
    collab_item_vecs: np.ndarray | None = None,
    num_candidates: int = 500,
    num_collab_candidates: int = 500,
    max_groups: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build grouped LambdaRank dataset that mirrors online ranking.

    Each group is exactly what serving would hand the ranker: the union of the user's top
    ``num_candidates`` items by two-tower ANN score and, when ``collab_item_vecs`` is given,
    top ``num_collab_candidates`` by the ContentVAE collab score, minus items already seen in
    training, labelled 1 if the user interacted with them in the validation period. Groups
    without a positive are skipped (they carry no LambdaRank signal).

    Sampling negatives from the *top* of the ANN list while adding positives regardless of
    their ANN rank (the previous scheme) made high ANN scores look like negatives, so the
    ranker learned to invert the retrieval order (Spearman -0.75 on MovieLens cold items).

    Validation positives are almost never cold items (0.02% on MovieLens 1M), so a ranker
    trained on them alone never sees what a cold item looks like and mis-orders them. When
    ``cold_item_vectors``/``cold_vae_embs`` are given, items are also shown *as if cold*: the
    representation the serving stack uses for an item with no interactions (content-only VAE
    embedding, two-tower vector encoded with cold stats, popularity 0, age 0, is_cold 1):

    - ``cold_group_rate``: chance that an entity gets an extra group in which every candidate
      is simulated cold (teaches the ordering among cold items).
    - ``cold_item_rate``: chance that each candidate in a regular group is simulated cold
      (teaches how cold and warm items compare inside one list, as in serving).
    - ``cold_pool``: item indices that all-cold groups draw candidates from (default: every
      item). Hiding the history of long-established items does not make them look like new
      releases: their content still predicts their popularity, so a ranker trained on them
      learns to trust content-derived popularity signals that fail on real new items. The
      training pipeline passes the most recently introduced items instead.
    """
    rng = np.random.default_rng(seed)
    pool_mask: np.ndarray | None = None
    if cold_pool is not None:
        pool_mask = np.zeros(len(item_ids), dtype=bool)
        pool_mask[np.asarray(cold_pool, dtype=np.int64)] = True
    # Group validation positives by entity
    val_by_entity: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for eid, iid, ts in zip(
        val_df["entity_id"].to_list(),
        val_df["item_id"].to_list(),
        val_df["timestamp"].to_list(),
        strict=True,
    ):
        i_idx = item_to_idx.get(iid)
        if i_idx is not None and eid in entity_sessions:
            val_by_entity[eid].append((i_idx, int(ts)))

    entities = list(val_by_entity.keys())
    if len(entities) > max_groups:
        rng.shuffle(entities)
        entities = entities[:max_groups]

    all_features: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    groups: list[int] = []

    user_tower.eval()
    with torch.no_grad():
        for eid in entities:
            pos_pairs = val_by_entity[eid]
            pos_items = list(dict.fromkeys(p[0] for p in pos_pairs))
            ref_ts = pos_pairs[0][1]
            sess = entity_sessions[eid]

            s_mean = np.asarray(sess["session_mean_emb"], dtype=np.float32)
            s_last = np.asarray(sess["session_last_emb"], dtype=np.float32)
            u_vae = np.asarray(sess["vae_latent"], dtype=np.float32)
            sess_len = int(sess["session_len"])
            mean_val = float(sess["mean_event_val"])
            last_ts = int(sess["last_timestamp"])
            recency_hrs = max(0.0, (ref_ts - last_ts) / 3600.0) if last_ts > 0 else 24.0
            has_hist = 1.0 if sess_len > 0 else 0.0

            u_stats = np.asarray(
                [[np.log1p(sess_len), mean_val, np.log1p(recency_hrs), has_hist]],
                dtype=np.float32,
            )
            u_vec = (
                user_tower(
                    torch.from_numpy(s_mean[None, :]),
                    torch.from_numpy(s_last[None, :]),
                    torch.from_numpy(u_stats),
                    torch.from_numpy(u_vae[None, :]),
                )
                .numpy()
                .reshape(-1)
            )

            ann_real = item_vectors @ u_vec
            ann_cold = cold_item_vectors @ u_vec if cold_item_vectors is not None else None
            ann_cold_pool = ann_cold
            if ann_cold is not None and pool_mask is not None:
                ann_cold_pool = np.where(pool_mask, ann_cold, -np.inf)
            cat_counts: dict[str, int] = sess.get("category_counts", {})

            group_kinds = ["regular"]
            if ann_cold is not None and rng.random() < cold_group_rate:
                group_kinds.append("all_cold")

            for kind in group_kinds:
                is_cold_kind = kind == "all_cold" and ann_cold_pool is not None
                all_ann = ann_cold_pool if is_cold_kind else ann_real
                seen = train_seen.get(eid, set()) if train_seen else set()
                seen_arr = np.fromiter(seen, dtype=np.int64, count=len(seen))
                top = _top_unseen(all_ann, num_candidates, seen_arr)
                top = top[np.isfinite(all_ann[top])]
                if kind == "regular" and collab_item_vecs is not None and num_collab_candidates:
                    collab_scores = collab_item_vecs @ collab_user_vector(u_vae)
                    collab_top = _top_unseen(collab_scores, num_collab_candidates, seen_arr)
                    top = np.union1d(top, collab_top)
                elif (
                    is_cold_kind
                    and collab_item_vecs is not None
                    and cold_vae_embs is not None
                    and num_collab_candidates
                ):
                    # Serving also retrieves cold items by the collab vector, which finds far
                    # more of them than the two-tower vector (recall@500 0.61 vs 0.13 on
                    # MovieLens 25M). Cold items share a near-constant VAE bias, so within an
                    # all-cold list the collab order is the content-only embedding's dot product.
                    cold_collab = cold_vae_embs @ u_vae
                    if pool_mask is not None:
                        cold_collab = np.where(pool_mask, cold_collab, -np.inf)
                    collab_top = _top_unseen(cold_collab, num_collab_candidates, seen_arr)
                    collab_top = collab_top[np.isfinite(cold_collab[collab_top])]
                    top = np.union1d(top, collab_top)
                if top.size < 2:
                    continue
                pos_set = set(pos_items)
                if not any(int(i) in pos_set for i in top):
                    continue  # no positive retrieved: nothing for LambdaRank to learn
                cand_arr = top.astype(np.int64)

                # Which candidates are presented with their cold-start representation
                if kind == "all_cold":
                    simulated = np.ones(cand_arr.size, dtype=bool)
                elif ann_cold is not None and cold_item_rate > 0.0:
                    simulated = rng.random(cand_arr.size) < cold_item_rate
                else:
                    simulated = np.zeros(cand_arr.size, dtype=bool)

                cand_ann = np.where(
                    simulated,
                    ann_cold[cand_arr] if ann_cold is not None else 0.0,
                    ann_real[cand_arr],
                ).astype(np.float32)
                # Order by the ANN score the item would have online (mirrors Top-500 retrieval)
                order = np.argsort(-cand_ann)
                cand_arr, cand_ann, simulated = cand_arr[order], cand_ann[order], simulated[order]

                vae_rows = item_vae_embs[cand_arr]
                if cold_vae_embs is not None and simulated.any():
                    vae_rows = np.where(simulated[:, None], cold_vae_embs[cand_arr], vae_rows)

                feats = build_ranker_features(
                    ann_scores=cand_ann,
                    item_content_embs=item_content_embs[cand_arr],
                    item_vae_embs=vae_rows,
                    item_popularity=np.where(simulated, 0.0, item_pop[cand_arr]),
                    item_age_days=np.where(simulated, 0.0, item_age_days[cand_arr]),
                    item_categories=[item_categories[i] for i in cand_arr],
                    is_cold_item=np.where(simulated, 1.0, is_cold_item[cand_arr]),
                    session_mean_emb=s_mean,
                    session_last_emb=s_last,
                    user_vae_latent=u_vae,
                    user_session_len=sess_len,
                    user_mean_event_val=mean_val,
                    recency_hours=recency_hrs,
                    session_category_counts=cat_counts,
                )
                labels = np.asarray(
                    [1 if int(i) in pos_set else 0 for i in cand_arr], dtype=np.int32
                )
                all_features.append(feats)
                all_labels.append(labels)
                groups.append(int(cand_arr.size))

    if not all_features:
        raise RuntimeError("No valid validation groups available to train LightGBMRanker")

    return np.vstack(all_features), np.concatenate(all_labels), groups


def run_training_pipeline(
    data_dir: str | Path,
    artifacts_dir: str | Path,
    *,
    vae_epochs: int = 10,
    two_tower_epochs: int = 6,
    ranker_estimators: int = 60,
    ranker_cold_group_rate: float = 0.5,
    ranker_cold_item_rate: float = 0.1,
    ranker_cold_pool_fraction: float = 0.1,
    ranker_monotone: bool = True,
    latent_dim: int = 64,
    qdrant_url: str | None = None,
    qdrant_path: str | Path | None = None,
    redis_url: str | None = None,
    qdrant_client: QdrantClient | None = None,
    redis_client: Any | None = None,
    seed: int = 42,
) -> TrainingArtifacts:
    """Train ContentVAE -> TwoTower -> LightGBMRanker, export ONNX, and populate serving stores."""
    t0 = time.perf_counter()
    data_path = Path(data_dir)
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    manifest = DatasetManifest.load(data_path / "manifest.json")
    entities_df = pl.read_parquet(data_path / ENTITIES_FILE)
    items_df = pl.read_parquet(data_path / ITEMS_FILE)
    train_df = pl.read_parquet(data_path / TRAIN_FILE)
    val_df = pl.read_parquet(data_path / VAL_FILE)

    entity_ids = entities_df["entity_id"].to_list()
    item_ids = items_df["item_id"].to_list()
    entity_to_idx = {eid: idx for idx, eid in enumerate(entity_ids)}
    item_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}

    content_embs = np.asarray(items_df["content_embedding"].to_list(), dtype=np.float32)
    item_pop = items_df["popularity_score"].to_numpy().astype(np.float32)
    item_created = items_df["created_at"].to_numpy().astype(np.int64)
    item_titles = items_df["title"].to_list()
    item_categories = items_df["category"].to_list()

    ref_ts = int(manifest.train_max_timestamp or train_df["timestamp"].max() or 1_700_000_000)  # type: ignore[arg-type]
    item_age_days = np.maximum(0.0, (ref_ts - item_created) / 86_400.0).astype(np.float32)

    interaction_mat = _build_interaction_matrix(train_df, entity_to_idx, item_to_idx)
    warm_item_mask = np.asarray(interaction_mat.getnnz(axis=0)) > 0
    is_cold_item = (~warm_item_mask).astype(np.float32)

    item_stats = np.column_stack(
        [item_pop, np.log1p(item_age_days), is_cold_item]
    ).astype(np.float32)

    # 1. Train ContentVAE (whitened residual content-aware multinomial VAE)
    vae_cfg = ContentVAEConfig(
        num_items=len(item_ids),
        content_dim=manifest.embedding_dim,
        latent_dim=latent_dim,
        epochs=vae_epochs,
        seed=seed,
    )
    vae_model, whitener, _vae_summary = ContentVAETrainer(vae_cfg).fit(
        interaction_mat, content_embs
    )

    # Compute deterministic user & item ContentVAE representations
    user_vae_latents = np.zeros((len(entity_ids), latent_dim), dtype=np.float32)
    row_nnz = np.diff(interaction_mat.indptr)
    active_u = np.flatnonzero(row_nnz > 0)
    for start in range(0, active_u.size, 256):
        batch_u = active_u[start : start + 256]
        dense_u = torch.from_numpy(interaction_mat[batch_u].toarray().astype(np.float32))
        user_vae_latents[batch_u] = vae_model.get_user_latents(dense_u)

    item_vae_embs = vae_model.get_item_representations(warm_item_mask=warm_item_mask)

    # 2. Train TwoTower retrieval model on strict chronological sessions
    tt_data, entity_sessions = _build_chronological_two_tower_data(
        train_df,
        entity_to_idx,
        item_to_idx,
        content_embs,
        item_stats,
        user_vae_latents,
        item_vae_embs,
    )
    # Populate category counts per entity session for zero-skew ranker features
    item_cat_map = dict(zip(item_ids, item_categories, strict=True))
    for sess in entity_sessions.values():
        cat_counts: dict[str, int] = {}
        for iid in sess["recent_item_ids"]:
            cat = item_cat_map.get(iid, "Unknown")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        sess["category_counts"] = cat_counts

    tt_cfg = TwoTowerConfig(
        content_dim=manifest.embedding_dim,
        vae_dim=latent_dim,
        output_dim=latent_dim,
        epochs=two_tower_epochs,
        seed=seed,
    )
    tt_model, _tt_summary = TwoTowerTrainer(tt_cfg).fit(tt_data)
    item_vectors = tt_model.encode_items(content_embs, item_stats, item_vae_embs)
    item_vae_bias = vae_model.item_bias.detach().cpu().numpy().astype(np.float32)
    collab_vecs = collab_item_vectors(item_vae_embs, item_vae_bias)

    # Cold-start view of every item (what serving uses for an item with no interactions):
    # content-only VAE embedding, two-tower vector encoded with [popularity 0, age 0, is_cold 1]
    cold_vae_embs = vae_model.get_item_representations(
        warm_item_mask=np.zeros(len(item_ids), dtype=bool)
    )
    cold_stats = np.zeros_like(item_stats)
    cold_stats[:, 2] = 1.0
    cold_item_vectors = tt_model.encode_items(content_embs, cold_stats, cold_vae_embs)
    # All-cold ranker groups use the newest items that have training history: the closest
    # stand-in for genuinely new items (see `_build_ranker_dataset`)
    cold_pool: np.ndarray | None = None
    if ranker_cold_pool_fraction < 1.0:
        warm_idx = np.flatnonzero(warm_item_mask)
        n_pool = max(2, int(round(ranker_cold_pool_fraction * warm_idx.size)))
        cold_pool = warm_idx[np.argsort(-item_created[warm_idx], kind="stable")[:n_pool]]

    # 3. Train LightGBMRanker on validation candidates + hard ANN negatives
    x_rank, y_rank, groups = _build_ranker_dataset(
        val_df,
        entity_sessions,
        item_ids,
        item_to_idx,
        item_vectors,
        content_embs,
        item_vae_embs,
        item_pop,
        item_age_days,
        item_categories,
        is_cold_item,
        tt_model.user_tower,
        cold_item_vectors=cold_item_vectors,
        cold_vae_embs=cold_vae_embs,
        cold_group_rate=ranker_cold_group_rate,
        cold_item_rate=ranker_cold_item_rate,
        cold_pool=cold_pool,
        collab_item_vecs=collab_vecs,
        train_seen={
            eid: set(interaction_mat[u_idx].indices.tolist())
            for eid, u_idx in entity_to_idx.items()
        },
        seed=seed,
    )
    ranker_cfg = RankerConfig(n_estimators=ranker_estimators, random_state=seed)
    if not ranker_monotone:
        ranker_cfg = ranker_cfg.model_copy(update={"monotone_increasing": ()})
    ranker = LightGBMRanker(ranker_cfg)
    ranker.fit(x_rank, y_rank, groups)

    # 4. Export ONNX models + verify < 1e-5 parity
    exporter = ONNXExporter(tolerance=1e-5)
    user_parity = exporter.export_user_encoder(
        tt_model.user_tower, art_path / "user_encoder.onnx", seed=seed
    )
    ranker_parity = exporter.export_ranker(
        ranker,
        art_path / "ranker.onnx",
        verify_features=x_rank[: min(500, x_rank.shape[0])],
        seed=seed,
    )

    vae_parity = exporter.export_vae_encoder(vae_model, art_path / "vae_encoder.onnx", seed=seed)

    export_manifest = ExportManifest(
        content_dim=manifest.embedding_dim,
        vae_dim=latent_dim,
        output_dim=latent_dim,
        num_items=len(item_ids),
        num_entities=len(entity_ids),
        qdrant_collection=DEFAULT_QDRANT_COLLECTION,
        user_encoder_parity=user_parity,
        ranker_parity=ranker_parity,
        reference_timestamp=ref_ts,
        vae_encoder_file="vae_encoder.onnx",
        vae_encoder_parity=vae_parity,
    )
    export_manifest.save(art_path / "export_manifest.json")

    # Save catalog payloads & initial sessions for local serving / subsequent re-sync
    item_payloads = [
        CatalogItemPayload(
            item_id=item_ids[i],
            title=item_titles[i],
            category=item_categories[i],
            popularity_score=float(item_pop[i]),
            created_at=int(item_created[i]),
            is_cold_item=bool(is_cold_item[i] > 0.5),
            content_embedding=[round(float(x), 6) for x in content_embs[i]],
            vae_item_emb=[round(float(x), 6) for x in item_vae_embs[i]],
            vae_item_bias=round(float(item_vae_bias[i]), 6),
        )
        for i in range(len(item_ids))
    ]

    np.save(art_path / "item_vectors.npy", item_vectors)
    (art_path / "item_payloads.json").write_text(
        json.dumps([p.__dict__ for p in item_payloads]), encoding="utf-8"
    )
    (art_path / "entity_sessions.json").write_text(
        json.dumps(entity_sessions), encoding="utf-8"
    )
    (art_path / "whitener.json").write_text(json.dumps(whitener.state_dict()), encoding="utf-8")

    # 5. Upsert vectors to Qdrant & metadata/sessions to Redis when configured
    owned_qdrant = False
    if qdrant_client is None and (qdrant_url or qdrant_path):
        qdrant_client = (
            QdrantClient(url=qdrant_url)
            if qdrant_url
            else QdrantClient(path=str(qdrant_path))
        )
        owned_qdrant = True
    if qdrant_client is not None:
        try:
            exporter.upsert_qdrant_items(qdrant_client, item_vectors, item_payloads)
        finally:
            if owned_qdrant:
                qdrant_client.close()

    if redis_client is None and redis_url:
        redis_client = redis.from_url(redis_url, decode_responses=True)
    if redis_client is not None:
        exporter.populate_redis_store(redis_client, item_payloads, entity_sessions)

    elapsed = time.perf_counter() - t0
    return TrainingArtifacts(
        artifacts_dir=art_path,
        export_manifest=export_manifest,
        item_vectors=item_vectors,
        item_payloads=item_payloads,
        entity_sessions=entity_sessions,
        elapsed_seconds=elapsed,
    )


def sync_stores_from_artifacts(
    artifacts_dir: str | Path,
    *,
    qdrant_url: str | None = None,
    qdrant_path: str | Path | None = None,
    redis_url: str | None = None,
    qdrant_client: QdrantClient | None = None,
    redis_client: Any | None = None,
) -> dict[str, int]:
    """Load pre-exported artifacts into Qdrant and Redis for serving."""
    art_path = Path(artifacts_dir)
    item_vectors = np.load(art_path / "item_vectors.npy")
    raw_payloads = json.loads((art_path / "item_payloads.json").read_text(encoding="utf-8"))
    payloads = [CatalogItemPayload(**row) for row in raw_payloads]
    entity_sessions = json.loads((art_path / "entity_sessions.json").read_text(encoding="utf-8"))

    exporter = ONNXExporter()
    stats: dict[str, int] = {}

    owned_qdrant = False
    if qdrant_client is None and (qdrant_url or qdrant_path):
        qdrant_client = (
            QdrantClient(url=qdrant_url)
            if qdrant_url
            else QdrantClient(path=str(qdrant_path))
        )
        owned_qdrant = True
    if qdrant_client is not None:
        try:
            stats["qdrant_upserted"] = exporter.upsert_qdrant_items(
                qdrant_client, item_vectors, payloads
            )
        finally:
            if owned_qdrant:
                qdrant_client.close()

    if redis_client is None and redis_url:
        redis_client = redis.from_url(redis_url, decode_responses=True)
    if redis_client is not None:
        stats.update(exporter.populate_redis_store(redis_client, payloads, entity_sessions))

    return stats


def main(argv: list[str] | None = None) -> TrainingArtifacts:
    parser = argparse.ArgumentParser(
        prog="veyra-train",
        description="Train Veyra models, export ONNX with < 1e-5 parity, and sync stores.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/dev"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--vae-epochs", type=int, default=10)
    parser.add_argument("--two-tower-epochs", type=int, default=6)
    parser.add_argument("--ranker-estimators", type=int, default=60)
    parser.add_argument("--qdrant-url", type=str, default=None)
    parser.add_argument("--qdrant-path", type=Path, default=None)
    parser.add_argument("--redis-url", type=str, default=None)
    parser.add_argument("--sync-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.sync_only:
        stats = sync_stores_from_artifacts(
            args.artifacts_dir,
            qdrant_url=args.qdrant_url,
            qdrant_path=args.qdrant_path,
            redis_url=args.redis_url,
        )
        print(f"[veyra.export] Synced stores from {args.artifacts_dir}: {stats}")
        manifest = ExportManifest.load(args.artifacts_dir / "export_manifest.json")
        return TrainingArtifacts(
            artifacts_dir=args.artifacts_dir,
            export_manifest=manifest,
            item_vectors=np.empty((0, 0), dtype=np.float32),
            item_payloads=[],
            entity_sessions={},
            elapsed_seconds=0.0,
        )

    result = run_training_pipeline(
        args.data_dir,
        args.artifacts_dir,
        vae_epochs=args.vae_epochs,
        two_tower_epochs=args.two_tower_epochs,
        ranker_estimators=args.ranker_estimators,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        redis_url=args.redis_url,
        seed=args.seed,
    )
    m = result.export_manifest
    print(
        f"[veyra.train] Completed in {result.elapsed_seconds:.2f}s -> {result.artifacts_dir} | "
        f"user_encoder max_drift={m.user_encoder_parity.max_abs_diff:.2e}, "
        f"ranker max_drift={m.ranker_parity.max_abs_diff:.2e}"
    )
    return result


if __name__ == "__main__":
    main()
