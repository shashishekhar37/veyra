"""Veyra: Production cold-to-warm recommendation engine.

Public names are imported lazily, so ``import veyra`` stays cheap and a serving-only install
(``pip install "veyra-recsys[serve]"``) never pulls in PyTorch or LightGBM. The data contract needs
``pip install "veyra-recsys[data]"`` and training classes such as ``ContentVAE`` need
``pip install "veyra-recsys[train]"``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from veyra._lazy import lazy_getattr

__version__ = "0.1.1"

_EXPORTS: dict[str, str] = {
    # Data contract (veyra-recsys[data])
    "ContractValidationError": "veyra.data.contract",
    "DataContract": "veyra.data.contract",
    "DatasetManifest": "veyra.data.contract",
    "EntityRecord": "veyra.data.contract",
    "EventRecord": "veyra.data.contract",
    "ItemRecord": "veyra.data.contract",
    "SplitConfig": "veyra.data.contract",
    "SplitResult": "veyra.data.contract",
    "TemporalSplitter": "veyra.data.contract",
    # Evaluation (core install)
    "EvaluationReport": "veyra.evaluation.metrics",
    "catalog_coverage": "veyra.evaluation.metrics",
    "evaluate_recommendations": "veyra.evaluation.metrics",
    "mrr_at_k": "veyra.evaluation.metrics",
    "ndcg_at_k": "veyra.evaluation.metrics",
    "recall_at_k": "veyra.evaluation.metrics",
    # Re-ranking (core install)
    "CandidateItem": "veyra.rerank.pipeline",
    "EpsilonGreedyExplorer": "veyra.rerank.pipeline",
    "RankedItem": "veyra.rerank.pipeline",
    "RerankConfig": "veyra.rerank.pipeline",
    "RerankPipeline": "veyra.rerank.pipeline",
    "SlidingWindowDeduplicator": "veyra.rerank.pipeline",
    "mmr_rerank": "veyra.rerank.pipeline",
    # Export manifest (core install)
    "ExportManifest": "veyra.export.manifest",
    "ParityReport": "veyra.export.manifest",
    # Training stack (veyra-recsys[train])
    "ONNXExporter": "veyra.export.onnx_exporter",
    "ContentVAE": "veyra.models.content_vae",
    "ContentVAEConfig": "veyra.models.content_vae",
    "ContentVAETrainer": "veyra.models.content_vae",
    "ContentWhitener": "veyra.models.content_vae",
    "LightGBMRanker": "veyra.models.ranker",
    "RankerConfig": "veyra.models.ranker",
    "ItemTower": "veyra.models.two_tower",
    "TwoTower": "veyra.models.two_tower",
    "TwoTowerConfig": "veyra.models.two_tower",
    "TwoTowerTrainer": "veyra.models.two_tower",
    "UserTower": "veyra.models.two_tower",
}

__all__ = [
    "__version__",
    "CandidateItem",
    "ContentVAE",
    "ContentVAEConfig",
    "ContentVAETrainer",
    "ContentWhitener",
    "ContractValidationError",
    "DataContract",
    "DatasetManifest",
    "EntityRecord",
    "EpsilonGreedyExplorer",
    "EvaluationReport",
    "EventRecord",
    "ExportManifest",
    "ItemRecord",
    "ItemTower",
    "LightGBMRanker",
    "ONNXExporter",
    "ParityReport",
    "RankedItem",
    "RankerConfig",
    "RerankConfig",
    "RerankPipeline",
    "SlidingWindowDeduplicator",
    "SplitConfig",
    "SplitResult",
    "TemporalSplitter",
    "TwoTower",
    "TwoTowerConfig",
    "TwoTowerTrainer",
    "UserTower",
    "catalog_coverage",
    "evaluate_recommendations",
    "mmr_rerank",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
]

__getattr__, __dir__ = lazy_getattr(__name__, _EXPORTS, globals())

if TYPE_CHECKING:
    from veyra.data.contract import (
        ContractValidationError,
        DataContract,
        DatasetManifest,
        EntityRecord,
        EventRecord,
        ItemRecord,
        SplitConfig,
        SplitResult,
        TemporalSplitter,
    )
    from veyra.evaluation.metrics import (
        EvaluationReport,
        catalog_coverage,
        evaluate_recommendations,
        mrr_at_k,
        ndcg_at_k,
        recall_at_k,
    )
    from veyra.export.manifest import ExportManifest, ParityReport
    from veyra.export.onnx_exporter import ONNXExporter
    from veyra.models.content_vae import (
        ContentVAE,
        ContentVAEConfig,
        ContentVAETrainer,
        ContentWhitener,
    )
    from veyra.models.ranker import LightGBMRanker, RankerConfig
    from veyra.models.two_tower import (
        ItemTower,
        TwoTower,
        TwoTowerConfig,
        TwoTowerTrainer,
        UserTower,
    )
    from veyra.rerank.pipeline import (
        CandidateItem,
        EpsilonGreedyExplorer,
        RankedItem,
        RerankConfig,
        RerankPipeline,
        SlidingWindowDeduplicator,
        mmr_rerank,
    )
