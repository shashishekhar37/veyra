"""Retrieval and ranking models for Veyra.

``build_ranker_features`` and the feature names need only NumPy. The models themselves need
``pip install "veyra-recsys[train]"`` and are imported on first use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from veyra._lazy import lazy_getattr
from veyra.models.features import (
    NUM_RANKER_FEATURES,
    RANKER_FEATURE_NAMES,
    blend_cold_item_order,
    build_ranker_features,
)

_EXPORTS: dict[str, str] = {
    "ContentVAE": "veyra.models.content_vae",
    "ContentVAEConfig": "veyra.models.content_vae",
    "ContentVAETrainer": "veyra.models.content_vae",
    "ContentVAEUserEncoder": "veyra.models.content_vae",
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
    "NUM_RANKER_FEATURES",
    "RANKER_FEATURE_NAMES",
    "blend_cold_item_order",
    "build_ranker_features",
    "ContentVAE",
    "ContentVAEConfig",
    "ContentVAETrainer",
    "ContentVAEUserEncoder",
    "ContentWhitener",
    "ItemTower",
    "LightGBMRanker",
    "RankerConfig",
    "TwoTower",
    "TwoTowerConfig",
    "TwoTowerTrainer",
    "UserTower",
]

__getattr__, __dir__ = lazy_getattr(__name__, _EXPORTS, globals())

if TYPE_CHECKING:
    from veyra.models.content_vae import (
        ContentVAE,
        ContentVAEConfig,
        ContentVAETrainer,
        ContentVAEUserEncoder,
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
