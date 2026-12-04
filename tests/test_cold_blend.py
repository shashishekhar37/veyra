"""Cold items keep the ranker's slots; the collab score decides which cold item fills each."""

from __future__ import annotations

import numpy as np

from veyra.models.features import blend_cold_item_order

#               warm  cold  warm  cold  cold
RANK = np.array([5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
COLD = np.array([0, 1, 0, 1, 1], dtype=np.float32)
# Collab prefers the cold items in reverse ranker order: index 4, then 3, then 1
COLLAB = np.array([0.0, 0.1, 0.0, 0.5, 0.9], dtype=np.float32)


def test_weight_zero_keeps_ranker_scores() -> None:
    out = blend_cold_item_order(RANK, COLD, COLLAB, 0.0)
    np.testing.assert_array_equal(out, RANK)
    assert out is not RANK


def test_weight_one_orders_cold_slots_by_collab() -> None:
    out = blend_cold_item_order(RANK, COLD, COLLAB, 1.0)
    # Warm items are untouched
    assert out[0] == 5.0 and out[2] == 3.0
    # Cold slots (scores 4, 2, 1) are refilled in collab order: 4 -> idx 4, 2 -> idx 3, 1 -> idx 1
    np.testing.assert_allclose([out[4], out[3], out[1]], [4.0, 2.0, 1.0], atol=1e-9)
    # The final list keeps warm/cold interleaving: warm, cold, warm, cold, cold
    order = np.argsort(-out)
    np.testing.assert_array_equal(COLD[order], [0, 1, 0, 1, 1])
    np.testing.assert_array_equal(order, [0, 4, 2, 3, 1])


def test_half_weight_blends_both_rankings() -> None:
    # Cold items 1, 3, 4. Ranker order: 1, 3, 4 (rank fractions 0, 0.5, 1).
    # Collab order: 3, 4, 1 (fractions: item 3 -> 0, item 4 -> 0.5, item 1 -> 1).
    collab = np.array([0.0, 0.1, 0.0, 0.9, 0.5], dtype=np.float32)

    def cold_order(weight: float) -> list[int]:
        out = blend_cold_item_order(RANK, COLD, collab, weight)
        np.testing.assert_allclose(np.sort(out), np.sort(RANK), atol=1e-9)  # a permutation
        return [int(i) for i in np.argsort(-out) if COLD[i] > 0.5]

    assert cold_order(0.0) == [1, 3, 4]
    assert cold_order(1.0) == [3, 4, 1]
    # Blend: item 1 -> 0.5, item 3 -> 0.25, item 4 -> 0.75
    assert cold_order(0.5) == [3, 1, 4]


def test_tied_ranker_scores_still_follow_collab_order() -> None:
    """LightGBM often gives cold items identical scores; ties must not scramble the order."""
    n = 50
    rank = np.full(n, 0.25, dtype=np.float32)  # every cold item tied
    rank[:5] = [0.9, 0.8, 0.7, 0.6, 0.5]  # warm items above them
    cold = np.r_[np.zeros(5), np.ones(n - 5)].astype(np.float32)
    collab = np.random.default_rng(0).normal(size=n)
    out = blend_cold_item_order(rank, cold, collab, 1.0)
    order = np.argsort(-out, kind="stable")
    np.testing.assert_array_equal(order[:5], [0, 1, 2, 3, 4])  # warm items keep their places
    expected_cold = 5 + np.argsort(-collab[5:], kind="stable")
    np.testing.assert_array_equal(order[5:], expected_cold)


def test_single_cold_item_or_none_is_unchanged() -> None:
    one = np.array([0, 1, 0, 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(blend_cold_item_order(RANK, one, COLLAB, 1.0), RANK)
    none = np.zeros(5, dtype=np.float32)
    np.testing.assert_array_equal(blend_cold_item_order(RANK, none, COLLAB, 1.0), RANK)
