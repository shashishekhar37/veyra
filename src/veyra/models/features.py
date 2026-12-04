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
