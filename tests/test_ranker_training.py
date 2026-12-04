"""Ranker training groups must mirror online ranking (top-N ANN candidates, seen items removed)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import torch

from veyra.models.features import RANKER_FEATURE_NAMES
from veyra.train import _build_ranker_dataset

ANN = RANKER_FEATURE_NAMES.index("ann_score")
POP = RANKER_FEATURE_NAMES.index("item_popularity")
COLD = RANKER_FEATURE_NAMES.index("is_cold_item")


class _FixedUserTower(torch.nn.Module):
    def __init__(self, vec: np.ndarray) -> None:
        super().__init__()
        self.vec = torch.from_numpy(vec)

    def forward(self, *inputs: Any) -> torch.Tensor:
        return self.vec[None, :]


def _setup(n_items: int = 60, dim: int = 8) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    item_vectors = rng.normal(size=(n_items, dim)).astype(np.float32)
    user_vec = rng.normal(size=dim).astype(np.float32)
    ann = item_vectors @ user_vec
    by_ann = [int(i) for i in np.argsort(-ann)]
    session = {
        "session_mean_emb": [0.1] * dim,
        "session_last_emb": [0.1] * dim,
        "vae_latent": [0.0] * dim,
        "session_len": 3,
        "mean_event_val": 1.0,
        "last_timestamp": 0,
        "category_counts": {},
    }
    return {
        "rng": rng,
        "item_vectors": item_vectors,
        "user_vec": user_vec,
        "ann": ann,
        "by_ann": by_ann,
        "session": session,
        "n_items": n_items,
        "dim": dim,
    }


def _build(env: dict[str, Any], val_items: list[int], **kwargs: Any) -> Any:
    n, dim = env["n_items"], env["dim"]
    item_ids = [f"i{k}" for k in range(n)]
    val_df = pl.DataFrame(
        {
            "entity_id": ["u1"] * len(val_items),
            "item_id": [item_ids[k] for k in val_items],
            "timestamp": [100] * len(val_items),
        }
    )
    return _build_ranker_dataset(
        val_df,
        {"u1": env["session"]},
        item_ids,
        {iid: k for k, iid in enumerate(item_ids)},
        env["item_vectors"],
        np.ones((n, dim), dtype=np.float32),
        np.ones((n, dim), dtype=np.float32),
        np.full(n, 0.7, dtype=np.float32),
        np.full(n, 30.0, dtype=np.float32),
        ["c"] * n,
        np.zeros(n, dtype=np.float32),
        _FixedUserTower(env["user_vec"]),
        **kwargs,
    )


def test_groups_are_top_n_retrieval_without_seen_items() -> None:
    env = _setup()
    by_ann = env["by_ann"]
    seen = {by_ann[0], by_ann[2]}  # already consumed in training: never candidates
    positive_in_top = by_ann[5]
    positive_outside_top = by_ann[-1]  # retrieval would never surface it online

    x, y, groups = _build(
        env,
        [positive_in_top, positive_outside_top],
        train_seen={"u1": seen},
        num_candidates=10,
        cold_item_vectors=None,
    )
    assert groups == [10]
    expected = [k for k in by_ann if k not in seen][:10]
    np.testing.assert_allclose(x[:, ANN], env["ann"][expected], rtol=1e-6)
    # Only the retrieved positive is labelled; the unreachable one is not injected
    assert y.tolist() == [1 if k == positive_in_top else 0 for k in expected]


def test_group_without_retrieved_positive_is_skipped() -> None:
    env = _setup()
    try:
        _build(env, [env["by_ann"][-1]], num_candidates=10, cold_item_vectors=None)
    except RuntimeError as exc:
        assert "No valid validation groups" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected no trainable groups")


def test_all_cold_group_uses_cold_representation() -> None:
    env = _setup()
    cold_vectors = -env["item_vectors"]  # a different ordering than the warm vectors
    cold_by_ann = [int(i) for i in np.argsort(-(cold_vectors @ env["user_vec"]))]
    positives = [env["by_ann"][1], cold_by_ann[1]]

    x, y, groups = _build(
        env,
        positives,
        num_candidates=10,
        cold_item_vectors=cold_vectors,
        cold_vae_embs=np.zeros((env["n_items"], env["dim"]), dtype=np.float32),
        cold_group_rate=1.0,
        cold_item_rate=0.0,
    )
    assert groups == [10, 10]
    regular, cold = x[:10], x[10:]
    assert (regular[:, COLD] == 0).all() and (regular[:, POP] > 0).all()
    assert (cold[:, COLD] == 1).all() and (cold[:, POP] == 0).all()
    np.testing.assert_allclose(
        cold[:, ANN], (cold_vectors @ env["user_vec"])[cold_by_ann[:10]], rtol=1e-6
    )
    assert y[:10].sum() == 1 and y[10:].sum() == 1


def test_all_cold_groups_draw_only_from_cold_pool() -> None:
    env = _setup()
    cold_vectors = env["item_vectors"].copy()
    pool = np.asarray(env["by_ann"][20:35])  # excludes the 20 best-scoring items
    positives = [env["by_ann"][0], int(pool[3])]

    x, y, groups = _build(
        env,
        positives,
        num_candidates=10,
        cold_item_vectors=cold_vectors,
        cold_vae_embs=np.zeros((env["n_items"], env["dim"]), dtype=np.float32),
        cold_group_rate=1.0,
        cold_item_rate=0.0,
        cold_pool=pool,
    )
    assert groups == [10, 10]
    cold = x[10:]
    pool_scores = np.sort((cold_vectors @ env["user_vec"])[pool])[::-1][:10]
    np.testing.assert_allclose(cold[:, ANN], pool_scores, rtol=1e-6)
    assert y[10:].sum() == 1


def test_all_cold_groups_include_collab_candidates() -> None:
    """Serving retrieves cold items by the collab vector too, so training lists must as well."""
    env = _setup()
    rng = np.random.default_rng(3)
    dim, n = env["dim"], env["n_items"]
    u_vae = rng.normal(size=dim).astype(np.float32)
    env["session"] = {**env["session"], "vae_latent": u_vae.tolist()}
    cold_vae = rng.normal(size=(n, dim)).astype(np.float32)
    pool = np.asarray(env["by_ann"][20:40])
    tt_top = set(pool[:5].tolist())  # cold two-tower vectors equal the warm ones here
    collab_order = [int(i) for i in pool[np.argsort(-(cold_vae[pool] @ u_vae))]]
    target = next(i for i in collab_order if i not in tt_top)  # only collab retrieves it

    x, y, _ = _build(
        env,
        [target],
        num_candidates=5,
        num_collab_candidates=5,
        cold_item_vectors=env["item_vectors"],
        cold_vae_embs=cold_vae,
        collab_item_vecs=np.zeros((n, dim + 1), dtype=np.float32),
        cold_group_rate=1.0,
        cold_item_rate=0.0,
        cold_pool=pool,
    )
    cold_rows = x[:, COLD] == 1
    assert y[cold_rows].sum() == 1
    # Every all-cold candidate comes from the pool, ordered by its two-tower score
    pool_ann = set(np.round(env["ann"][pool], 5).tolist())
    assert set(np.round(x[cold_rows, ANN], 5).tolist()) <= pool_ann
    assert np.all(np.diff(x[cold_rows, ANN]) <= 0)


def test_ranker_is_monotone_in_similarity_features() -> None:
    from veyra.models.ranker import DEFAULT_MONOTONE_INCREASING, LightGBMRanker, RankerConfig

    rng = np.random.default_rng(1)
    n_groups, size = 60, 30
    x = rng.normal(size=(n_groups * size, len(RANKER_FEATURE_NAMES))).astype(np.float32)
    # Labels that *decrease* with ann_score: an unconstrained ranker would learn to invert it
    y = (x[:, ANN] + 0.3 * rng.normal(size=x.shape[0]) < -0.8).astype(np.int32)
    ranker = LightGBMRanker(RankerConfig(n_estimators=20, min_child_samples=5))
    ranker.fit(x, y, [size] * n_groups)

    base = np.tile(x[:1], (41, 1))
    for name in DEFAULT_MONOTONE_INCREASING:
        probe = base.copy()
        probe[:, RANKER_FEATURE_NAMES.index(name)] = np.linspace(-3, 3, 41, dtype=np.float32)
        scores = ranker.predict(probe)
        assert np.all(np.diff(scores) >= -1e-9), name
