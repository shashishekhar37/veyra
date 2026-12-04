"""Lazy attribute loading so optional extras are only imported when used."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

# Third-party modules that come from an optional extra, mapped to the extra that provides them
_EXTRA_FOR_MODULE: dict[str, str] = {
    "torch": "train",
    "lightgbm": "train",
    "onnx": "train",
    "onnxmltools": "train",
    "onnxscript": "train",
    "sklearn": "train",
    "scipy": "train",
    "certifi": "train",
    "polars": "data",
    "duckdb": "data",
    "qdrant_client": "serve",
    "redis": "serve",
    "onnxruntime": "serve",
}


def lazy_getattr(
    package: str, exports: dict[str, str], namespace: dict[str, Any]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Build module-level ``__getattr__``/``__dir__`` that import ``exports`` on first access.

    ``exports`` maps attribute name -> fully qualified module that defines it.
    """

    def __getattr__(name: str) -> Any:
        module_name = exports.get(name)
        if module_name is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            root = (exc.name or "").split(".")[0]
            extra = _EXTRA_FOR_MODULE.get(root)
            if extra is None:
                raise
            raise ModuleNotFoundError(
                f"{package}.{name} needs the optional dependency {root!r}. "
                f'Install it with: pip install "veyra-recsys[{extra}]"',
                name=exc.name,
            ) from exc
        value = getattr(module, name)
        namespace[name] = value  # cache so later lookups skip __getattr__
        return value

    def __dir__() -> list[str]:
        return sorted(set(namespace) | set(exports))

    return __getattr__, __dir__
