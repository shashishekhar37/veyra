"""Unit tests for vectorized NDCG@K, Recall@K, MRR@K, and Catalog Coverage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from veyra.evaluation.metrics import (
    catalog_coverage,
    evaluate_recommendations,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_perfect_ranking_metrics() -> None:
    recs = np.array([[10, 20, 30, 40], [5, 6, 7, 8]], dtype=np.int64)
    truth = [{10, 20}, {5}]

    assert ndcg_at_k(recs, truth, k=4) == pytest.approx(1.0)
    assert recall_at_k(recs, truth, k=4) == pytest.approx(1.0)
    assert mrr_at_k(recs, truth, k=4) == pytest.approx(1.0)
    assert catalog_coverage(recs, total_catalog_size=20, k=4) == pytest.approx(8 / 20)


def test_partial_ranking_analytical_values() -> None:
    # User 0: hit at rank 2 out of 2 relevant items -> DCG=1/log2(3), IDCG=1+1/log2(3)
    # User 1: zero hits -> NDCG = 0, Recall = 0, RR = 0
    recs = np.array([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=np.int64)
    truth = [{2, 99}, {50}]

    expected_ndcg_u0 = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(recs, truth, k=4) == pytest.approx(expected_ndcg_u0 / 2.0, abs=1e-6)
    assert recall_at_k(recs, truth, k=4) == pytest.approx(0.25, abs=1e-6)
    assert mrr_at_k(recs, truth, k=4) == pytest.approx(0.25, abs=1e-6)


def test_evaluate_recommendations_string_ids() -> None:
    recs = {
        "u1": ["a", "b", "c", "d"],
        "u2": ["c", "d", "e", "f"],
    }
    truth = {
        "u1": {"a", "d"},
        "u2": {"c"},
    }
    report = evaluate_recommendations(recs, truth, total_catalog_size=10)
    assert report.num_evaluated_entities == 2
    assert report.recall_at_20 == pytest.approx(1.0)
    assert report.mrr_at_20 == pytest.approx(1.0)
    assert report.coverage_at_20 == pytest.approx(0.6)
    assert 0.8 < report.ndcg_at_10 <= 1.0
