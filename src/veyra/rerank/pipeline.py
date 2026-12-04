"""Post-ranking pipeline: sliding-window dedup, vectorized MMR diversity, and exploration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class RerankConfig(BaseModel):
    """Configuration for Veyra's post-ranking pipeline."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=20, ge=1, le=200)
    lambda_diversity: float = Field(default=0.70, ge=0.0, le=1.0)
    epsilon_explore: float = Field(default=0.05, ge=0.0, le=0.5)
    max_per_category: int | None = Field(default=None, ge=1)
    explore_min_rank: int = Field(default=3, ge=1)


@dataclass(frozen=True)
class CandidateItem:
    """Ranked candidate entering the post-ranking stage."""

    item_id: str
    title: str
    category: str
    score: float
    embedding: np.ndarray
    is_cold_item: bool = False
    source: str = "ranked"


@dataclass(frozen=True)
class RankedItem:
    """Final item emitted after deduplication, MMR diversification, and exploration."""

    item_id: str
    title: str
    category: str
    score: float
    rank: int
    source: str
    is_cold_item: bool


class SlidingWindowDeduplicator:
    """Filters items seen or interacted with inside an entity's sliding window."""

    def filter(
        self,
        candidates: list[CandidateItem],
        seen_item_ids: set[str] | frozenset[str],
        *,
        min_remaining: int = 1,
    ) -> list[CandidateItem]:
        if not seen_item_ids or not candidates:
            return candidates
        filtered = [c for c in candidates if c.item_id not in seen_item_ids]
        # Never return an empty list if all candidates were previously seen
        if len(filtered) < min_remaining:
            return candidates
        return filtered


def mmr_rerank(
    candidates: list[CandidateItem],
    *,
    top_k: int = 20,
    lambda_diversity: float = 0.70,
    max_per_category: int | None = None,
) -> list[CandidateItem]:
    """Vectorized Maximal Marginal Relevance (MMR) selection over candidate embeddings.

    Iteratively chooses the candidate maximizing:
        ``lambda_diversity * norm_score(i) - (1 - lambda_diversity) * max_{j in S} cos(e_i, e_j)``
    """
    n = len(candidates)
    if n == 0:
        return []
    k = min(top_k, n)

    scores = np.fromiter((c.score for c in candidates), dtype=np.float32, count=n)
    s_min = float(scores.min())
    s_max = float(scores.max())
    if s_max - s_min > 1e-8:
        norm_scores = (scores - s_min) / (s_max - s_min)
    else:
        norm_scores = np.ones(n, dtype=np.float32)

    embs = np.vstack([np.asarray(c.embedding, dtype=np.float32) for c in candidates])
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    embs = embs / norms

    sim_matrix = embs @ embs.T  # [N, N] cosine similarity matrix

    selected_indices: list[int] = []
    available = np.ones(n, dtype=bool)
    max_sim_to_selected = np.full(n, -1.0, dtype=np.float32)
    cat_counts: dict[str, int] = {}

    # Seed with highest relevance item
    first_idx = int(np.argmax(norm_scores))
    selected_indices.append(first_idx)
    available[first_idx] = False
    cat_counts[candidates[first_idx].category] = 1
    max_sim_to_selected = sim_matrix[:, first_idx].copy()

    lam = float(lambda_diversity)
    div_w = 1.0 - lam

    for _ in range(1, k):
        mmr_scores = lam * norm_scores - div_w * max_sim_to_selected
        mmr_scores = np.where(available, mmr_scores, -np.inf)

        if max_per_category is not None:
            eligible = np.fromiter(
                (
                    available[i] and cat_counts.get(candidates[i].category, 0) < max_per_category
                    for i in range(n)
                ),
                dtype=bool,
                count=n,
            )
            if eligible.any():
                mmr_scores = np.where(eligible, mmr_scores, -np.inf)

        best_idx = int(np.argmax(mmr_scores))
        if not np.isfinite(mmr_scores[best_idx]):
            break
        selected_indices.append(best_idx)
        available[best_idx] = False
        cat = candidates[best_idx].category
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        np.maximum(max_sim_to_selected, sim_matrix[:, best_idx], out=max_sim_to_selected)

    return [candidates[i] for i in selected_indices]


class EpsilonGreedyExplorer:
    """Injects cold-start or long-tail items into exploration slots with probability epsilon."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def apply(
        self,
        selected: list[CandidateItem],
        pool: list[CandidateItem],
        *,
        epsilon: float = 0.05,
        min_rank_index: int = 3,
    ) -> list[CandidateItem]:
        if epsilon <= 0.0 or len(selected) <= min_rank_index or not pool:
            return selected

        selected_ids = {c.item_id for c in selected}
        # Prefer cold-start items first, then remaining high-scoring unexplored candidates
        unselected_cold = [c for c in pool if c.item_id not in selected_ids and c.is_cold_item]
        unselected_other = [
            c for c in pool if c.item_id not in selected_ids and not c.is_cold_item
        ]
        explore_pool = unselected_cold if unselected_cold else unselected_other
        if not explore_pool:
            return selected

        result = list(selected)
        pool_cursor = 0
        for slot in range(min_rank_index, len(result)):
            if pool_cursor >= len(explore_pool):
                break
            if float(self._rng.random()) < epsilon:
                cand = explore_pool[pool_cursor]
                pool_cursor += 1
                result[slot] = CandidateItem(
                    item_id=cand.item_id,
                    title=cand.title,
                    category=cand.category,
                    score=cand.score,
                    embedding=cand.embedding,
                    is_cold_item=cand.is_cold_item,
                    source="exploration",
                )
        return result


class RerankPipeline:
    """Composable post-ranking pipeline: Dedup -> MMR -> Epsilon-Greedy Exploration."""

    def __init__(
        self,
        config: RerankConfig | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        self.config = config or RerankConfig()
        self.deduplicator = SlidingWindowDeduplicator()
        self.explorer = EpsilonGreedyExplorer(seed=seed)

    def run(
        self,
        candidates: list[CandidateItem],
        *,
        seen_item_ids: set[str] | frozenset[str] = frozenset(),
        top_k: int | None = None,
        lambda_diversity: float | None = None,
        epsilon_explore: float | None = None,
    ) -> list[RankedItem]:
        k = top_k if top_k is not None else self.config.top_k
        lam = lambda_diversity if lambda_diversity is not None else self.config.lambda_diversity
        eps = epsilon_explore if epsilon_explore is not None else self.config.epsilon_explore

        deduped = self.deduplicator.filter(candidates, seen_item_ids)
        diversified = mmr_rerank(
            deduped,
            top_k=k,
            lambda_diversity=lam,
            max_per_category=self.config.max_per_category,
        )
        explored = self.explorer.apply(
            diversified,
            deduped,
            epsilon=eps,
            min_rank_index=self.config.explore_min_rank,
        )

        return [
            RankedItem(
                item_id=item.item_id,
                title=item.title,
                category=item.category,
                score=float(item.score),
                rank=idx + 1,
                source=item.source,
                is_cold_item=item.is_cold_item,
            )
            for idx, item in enumerate(explored)
        ]
