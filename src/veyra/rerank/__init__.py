"""Re-ranking pipeline: MMR diversity, sliding-window deduplication, and exploration."""

from veyra.rerank.pipeline import (
    CandidateItem,
    EpsilonGreedyExplorer,
    RankedItem,
    RerankConfig,
    RerankPipeline,
    SlidingWindowDeduplicator,
    mmr_rerank,
)

__all__ = [
    "CandidateItem",
    "EpsilonGreedyExplorer",
    "RankedItem",
    "RerankConfig",
    "RerankPipeline",
    "SlidingWindowDeduplicator",
    "mmr_rerank",
]
