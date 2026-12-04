"""Shared train/serve feature contract for LightGBMRanker (zero train/serve skew)."""

from __future__ import annotations

import numpy as np

RANKER_FEATURE_NAMES: tuple[str, ...] = (
    "ann_score",
    "content_sim_mean",
    "content_sim_last",
    "vae_score",
    "item_popularity",
    "item_age_days_log",
    "user_session_len_log",
    "user_mean_event_val",
    "recency_hours_log",
    "category_match_rate",
    "is_cold_item",
    "ann_rank_inv",
)

NUM_RANKER_FEATURES = len(RANKER_FEATURE_NAMES)


def _cosine_sim_vec_to_matrix(vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Fast vectorized cosine similarity between a 1D vector [D] and matrix [N, D]."""
    vec_f = np.asarray(vec, dtype=np.float32)
    mat_f = np.asarray(mat, dtype=np.float32)
    v_norm = float(np.linalg.norm(vec_f))
    if v_norm < 1e-8 or mat_f.shape[0] == 0:
        return np.zeros(mat_f.shape[0], dtype=np.float32)
    m_norms = np.linalg.norm(mat_f, axis=1)
    m_norms = np.where(m_norms < 1e-8, 1.0, m_norms)
    return ((mat_f @ vec_f) / (m_norms * v_norm)).astype(np.float32)


def build_ranker_features(
    *,
    ann_scores: np.ndarray,
    item_content_embs: np.ndarray,
    item_vae_embs: np.ndarray,
    item_popularity: np.ndarray,
    item_age_days: np.ndarray,
    item_categories: list[str],
    is_cold_item: np.ndarray,
    session_mean_emb: np.ndarray,
    session_last_emb: np.ndarray,
    user_vae_latent: np.ndarray,
    user_session_len: int,
    user_mean_event_val: float,
    recency_hours: float,
    session_category_counts: dict[str, int],
) -> np.ndarray:
    """Assemble the exact [N, 12] float32 feature matrix for Top-N candidates.

    This single vectorized function is called identically during offline LightGBM dataset
    generation and online FastAPI serving to guarantee zero train/serve feature skew.
    """
    n = int(ann_scores.shape[0])
    if n == 0:
        return np.empty((0, NUM_RANKER_FEATURES), dtype=np.float32)

    features = np.empty((n, NUM_RANKER_FEATURES), dtype=np.float32)

    features[:, 0] = np.asarray(ann_scores, dtype=np.float32)
    features[:, 1] = _cosine_sim_vec_to_matrix(session_mean_emb, item_content_embs)
    features[:, 2] = _cosine_sim_vec_to_matrix(session_last_emb, item_content_embs)

    u_vae = np.asarray(user_vae_latent, dtype=np.float32)
    if float(np.linalg.norm(u_vae)) > 1e-8:
        features[:, 3] = (np.asarray(item_vae_embs, dtype=np.float32) @ u_vae).astype(np.float32)
    else:
        features[:, 3] = 0.0

    features[:, 4] = np.asarray(item_popularity, dtype=np.float32)
    features[:, 5] = np.log1p(np.maximum(np.asarray(item_age_days, dtype=np.float32), 0.0))
    features[:, 6] = np.float32(np.log1p(max(0, user_session_len)))
    features[:, 7] = np.float32(user_mean_event_val)
    features[:, 8] = np.float32(np.log1p(max(0.0, recency_hours)))

    total_cat = max(1, sum(session_category_counts.values()))
    if session_category_counts:
        cat_rates = np.fromiter(
            (session_category_counts.get(cat, 0) / total_cat for cat in item_categories),
            dtype=np.float32,
            count=n,
        )
    else:
        cat_rates = np.zeros(n, dtype=np.float32)
    features[:, 9] = cat_rates

    features[:, 10] = np.asarray(is_cold_item, dtype=np.float32)
    features[:, 11] = (1.0 / (1.0 + np.arange(n, dtype=np.float32))).astype(np.float32)
    return features


def _rank_fraction(values: np.ndarray) -> np.ndarray:
    """Position of each value in descending order, scaled to [0, 1] (0 = highest).

    Tied values share their average position, so ties carry no arbitrary order.
    """
    n = values.size
    _, inverse, counts = np.unique(-values, return_inverse=True, return_counts=True)
    first = np.cumsum(counts) - counts
    ranks = (first + (counts - 1) / 2.0)[inverse]
    return ranks.astype(np.float64) / max(n - 1, 1)


def blend_cold_item_order(
    rank_scores: np.ndarray,
    is_cold_item: np.ndarray,
    collab_scores: np.ndarray,
    collab_weight: float,
) -> np.ndarray:
    """Reorder cold items among the slots the ranker gave them, blending in the collab score.

    The ranker decides *where* cold items go in the list (how many, and between which warm
    items). Which cold item fills each of those slots is decided by blending two rankings of
    the cold items: the ranker's and the ContentVAE collab score's (``collab_weight`` 0 keeps
    the ranker's order, 1 uses the collab order). Warm items and their scores are unchanged.

    On MovieLens 25M the ranker orders cold items far worse than the ContentVAE score does
    (cold NDCG@20 0.040 at weight 0, 0.168 at 0.5, 0.165 at 1); on MovieLens 1M it does
    better (0.328, 0.292, 0.256).

    Returns float64 scores in which cold items have swapped scores, so any later step (top-N
    selection, MMR) sees the blended order. LightGBM scores are piecewise constant and cold
    items, which share popularity 0 and age 0, often tie; the reassigned scores are therefore
    made strictly decreasing by a negligible amount, or sorting would scramble tied slots.
    """
    scores = np.asarray(rank_scores, dtype=np.float64)
    cold = np.flatnonzero(np.asarray(is_cold_item) > 0.5)
    if collab_weight <= 0.0 or cold.size < 2:
        return scores.copy()
    w = min(float(collab_weight), 1.0)
    ranker_rank = _rank_fraction(scores[cold])
    collab_rank = _rank_fraction(np.asarray(collab_scores, dtype=np.float64)[cold])
    # Ties in the blend keep the ranker's order
    order = np.lexsort((ranker_rank, (1.0 - w) * ranker_rank + w * collab_rank))
    slots = np.sort(scores[cold])[::-1]
    # Far below float32 resolution of the ranker's scores, so no slot overtakes a warm item
    step = 1e-12 * max(1.0, float(np.abs(slots).max()))
    out = scores.copy()
    out[cold[order]] = slots - step * np.arange(cold.size, dtype=np.float64)
    return out
