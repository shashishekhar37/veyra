"""Vectorized NumPy evaluation metrics: NDCG@K, Recall@K, MRR@K, and Catalog Coverage."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict


class EvaluationReport(BaseModel):
    """Aggregated offline ranking metrics across evaluated entities."""

    model_config = ConfigDict(extra="forbid")

    ndcg_at_10: float
    ndcg_at_20: float
    recall_at_20: float
    mrr_at_20: float
    coverage_at_20: float
    num_evaluated_entities: int


def _build_hit_matrix(
    recommended: np.ndarray,
    ground_truth: list[set[int]],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build binary hit matrix [U, K] and per-user ground-truth count vector [U]."""
    recs = np.asarray(recommended, dtype=np.int64)
    if recs.ndim != 2:
        raise ValueError(f"Expected 2D recommended matrix [U, M], got shape {recs.shape}")
    num_users = recs.shape[0]
    if len(ground_truth) != num_users:
        raise ValueError(
            f"recommended rows ({num_users}) must match ground_truth length ({len(ground_truth)})"
        )
    k_eff = min(k, recs.shape[1])
    top_k = recs[:, :k_eff]

    hits = np.zeros((num_users, k_eff), dtype=np.float32)
    gt_counts = np.zeros(num_users, dtype=np.int64)
    for u, truth_set in enumerate(ground_truth):
        gt_counts[u] = len(truth_set)
        if not truth_set:
            continue
        for pos in range(k_eff):
            if int(top_k[u, pos]) in truth_set:
                hits[u, pos] = 1.0
    return hits, gt_counts


def ndcg_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int = 20) -> float:
    """Compute mean Normalized Discounted Cumulative Gain @ K using vectorized NumPy ops."""
    if len(ground_truth) == 0 or np.asarray(recommended).size == 0:
        return 0.0
    hits, gt_counts = _build_hit_matrix(recommended, ground_truth, k)
    k_eff = hits.shape[1]
    if k_eff == 0:
        return 0.0

    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64))
    dcg = (hits * discounts[None, :]).sum(axis=1)

    # Vectorized IDCG via prefix sums of discounts
    cum_discounts = np.concatenate([[0.0], np.cumsum(discounts)])
    ideal_hits = np.minimum(gt_counts, k_eff)
    idcg = cum_discounts[ideal_hits]

    valid = idcg > 0.0
    if not valid.any():
        return 0.0
    return float(np.mean(dcg[valid] / idcg[valid]))


def recall_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int = 20) -> float:
    """Compute mean Recall @ K across all entities with non-empty ground truth."""
    if len(ground_truth) == 0 or np.asarray(recommended).size == 0:
        return 0.0
    hits, gt_counts = _build_hit_matrix(recommended, ground_truth, k)
    valid = gt_counts > 0
    if not valid.any():
        return 0.0
    recalls = hits[valid].sum(axis=1) / gt_counts[valid]
    return float(np.mean(recalls))


def mrr_at_k(recommended: np.ndarray, ground_truth: list[set[int]], k: int = 20) -> float:
    """Compute Mean Reciprocal Rank @ K."""
    if len(ground_truth) == 0 or np.asarray(recommended).size == 0:
        return 0.0
    hits, gt_counts = _build_hit_matrix(recommended, ground_truth, k)
    valid = gt_counts > 0
    if not valid.any():
        return 0.0
    valid_hits = hits[valid]
    has_hit = valid_hits.any(axis=1)
    first_pos = np.argmax(valid_hits, axis=1)
    rr = np.where(has_hit, 1.0 / (first_pos + 1.0), 0.0)
    return float(np.mean(rr))


def catalog_coverage(
    recommended: np.ndarray,
    total_catalog_size: int,
    k: int = 20,
) -> float:
    """Fraction of the total catalog surfaced across all users' Top-K recommendations."""
    recs = np.asarray(recommended, dtype=np.int64)
    if total_catalog_size <= 0 or recs.size == 0:
        return 0.0
    k_eff = min(k, recs.shape[1])
    unique_items = np.unique(recs[:, :k_eff])
    unique_items = unique_items[unique_items >= 0]
    return float(unique_items.size / total_catalog_size)


def evaluate_recommendations(
    recs_by_entity: dict[str, list[str]],
    truth_by_entity: dict[str, set[str]],
    total_catalog_size: int,
) -> EvaluationReport:
    """Evaluate string-ID recommendation lists against ground-truth sets."""
    common_entities = [eid for eid, gt in truth_by_entity.items() if gt and eid in recs_by_entity]
    if not common_entities:
        return EvaluationReport(
            ndcg_at_10=0.0,
            ndcg_at_20=0.0,
            recall_at_20=0.0,
            mrr_at_20=0.0,
            coverage_at_20=0.0,
            num_evaluated_entities=0,
        )

    item_to_int: dict[str, int] = {}

    def _intern(item_id: str) -> int:
        idx = item_to_int.get(item_id)
        if idx is None:
            idx = len(item_to_int)
            item_to_int[item_id] = idx
        return idx

    max_len = max(20, max(len(recs_by_entity[eid]) for eid in common_entities))
    rec_mat = np.full((len(common_entities), max_len), -1, dtype=np.int64)
    gt_list: list[set[int]] = []

    for row_idx, eid in enumerate(common_entities):
        rec_ids = recs_by_entity[eid][:max_len]
        for col_idx, iid in enumerate(rec_ids):
            rec_mat[row_idx, col_idx] = _intern(iid)
        gt_list.append({_intern(iid) for iid in truth_by_entity[eid]})

    return EvaluationReport(
        ndcg_at_10=round(ndcg_at_k(rec_mat, gt_list, k=10), 4),
        ndcg_at_20=round(ndcg_at_k(rec_mat, gt_list, k=20), 4),
        recall_at_20=round(recall_at_k(rec_mat, gt_list, k=20), 4),
        mrr_at_20=round(mrr_at_k(rec_mat, gt_list, k=20), 4),
        coverage_at_20=round(catalog_coverage(rec_mat, total_catalog_size, k=20), 4),
        num_evaluated_entities=len(common_entities),
    )
