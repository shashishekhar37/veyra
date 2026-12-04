"""Universal 3-file Parquet data contract and dataset adapters.

The contract and ``TemporalSplitter`` need ``pip install "veyra-recsys[data]"``. Dataset adapters
build TF-IDF embeddings and need ``pip install "veyra-recsys[train]"``. Both load on first use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from veyra._lazy import lazy_getattr

_CONTRACT_NAMES = (
    "ContractValidationError",
    "DataContract",
    "DatasetManifest",
    "EntityRecord",
    "EventRecord",
    "ItemRecord",
    "SplitConfig",
    "SplitResult",
    "TemporalSplitter",
)
_EXPORTS: dict[str, str] = {name: "veyra.data.contract" for name in _CONTRACT_NAMES}
_EXPORTS |= {
    name: "veyra.data.adapters"
    for name in (
        "ADAPTER_REGISTRY",
        "AmazonVideoAdapter",
        "DatasetAdapter",
        "MovieLensAdapter",
        "RetailRocketAdapter",
        "SyntheticCustomerAdapter",
        "get_adapter",
    )
}

__all__ = [
    "ContractValidationError",
    "DataContract",
    "DatasetManifest",
    "EntityRecord",
    "EventRecord",
    "ItemRecord",
    "SplitConfig",
    "SplitResult",
    "TemporalSplitter",
    "ADAPTER_REGISTRY",
    "AmazonVideoAdapter",
    "DatasetAdapter",
    "MovieLensAdapter",
    "RetailRocketAdapter",
    "SyntheticCustomerAdapter",
    "get_adapter",
]

__getattr__, __dir__ = lazy_getattr(__name__, _EXPORTS, globals())

if TYPE_CHECKING:
    from veyra.data.adapters import (
        ADAPTER_REGISTRY,
        AmazonVideoAdapter,
        DatasetAdapter,
        MovieLensAdapter,
        RetailRocketAdapter,
        SyntheticCustomerAdapter,
        get_adapter,
    )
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
