"""Command-line entry points: ``veyra-download``, ``veyra-train``, ``veyra-serve``, ``veyra-seed``.

Each command imports its implementation only when run, so a missing optional dependency (or,
on macOS, LightGBM's missing OpenMP runtime) becomes a one-line instruction instead of a
traceback.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_LIBOMP_HELP = (
    "LightGBM could not load the OpenMP runtime (libomp), which it needs on macOS and pip "
    "cannot install. Install it once with:\n\n    brew install libomp\n\n"
    "then run the command again. (On Linux the equivalent package is libgomp1.)"
)


def _load(module: str, attr: str, extra: str) -> Callable[..., Any]:
    """Import ``module.attr``, turning a missing extra or OpenMP into a clear exit message."""
    try:
        return getattr(importlib.import_module(module), attr)  # type: ignore[no-any-return]
    except ModuleNotFoundError as exc:
        missing = (exc.name or "a dependency").split(".")[0]
        if missing in {"veyra"}:
            raise
        raise SystemExit(
            f"This command needs the optional dependency {missing!r}. Install it with:\n\n"
            f'    pip install "veyra-recsys[{extra}]"'
        ) from exc
    except OSError as exc:
        if "libomp" in str(exc) or "libgomp" in str(exc):
            raise SystemExit(_LIBOMP_HELP) from exc
        raise


def download() -> None:
    """``veyra-download``: prepare a dataset in the 3-file Parquet contract."""
    _load("veyra.data.download", "main", "train")()


def train() -> None:
    """``veyra-train``: train ContentVAE, TwoTower and the ranker, then export ONNX."""
    _load("veyra.train", "main", "train")()


def seed() -> None:
    """``veyra-seed``: load a model version into external Qdrant and Redis, then exit."""
    sys.exit(_load("veyra.serve.seed", "main", "serve")())


def serve(argv: list[str] | None = None) -> None:
    """``veyra-serve``: run the recommendation API with uvicorn."""
    parser = argparse.ArgumentParser(
        prog="veyra-serve",
        description=(
            "Serve recommendations over HTTP. Settings come from VEYRA_* environment variables "
            "(see the README); the options below override the most common ones."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Folder written by veyra-train (default: $VEYRA_ARTIFACTS_DIR or ./artifacts)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to listen on (default 127.0.0.1, this machine only; 0.0.0.0 for all)",
    )
    parser.add_argument("--port", type=int, default=8000)
    stores = parser.add_mutually_exclusive_group()
    stores.add_argument(
        "--local-stores",
        dest="local_stores",
        action="store_true",
        default=None,
        help="Use in-process Redis and Qdrant: no setup, state is lost on exit",
    )
    stores.add_argument(
        "--external-stores",
        dest="local_stores",
        action="store_false",
        help="Use VEYRA_REDIS_URL and VEYRA_QDRANT_URL",
    )
    args = parser.parse_args(argv)

    settings_cls = _load("veyra.serve.config", "APISettings", "serve")
    create_app = _load("veyra.serve.main", "create_app", "serve")
    uvicorn = _load("uvicorn", "run", "serve")

    overrides: dict[str, Any] = {}
    if args.local_stores is not None:
        overrides["use_local_stores"] = args.local_stores
    elif "VEYRA_USE_LOCAL_STORES" not in os.environ:
        # Default: in-process stores unless the user pointed at real ones
        overrides["use_local_stores"] = not (
            os.environ.get("VEYRA_REDIS_URL") or os.environ.get("VEYRA_QDRANT_URL")
        )
    if args.artifacts_dir is not None:
        overrides["artifacts_dir"] = args.artifacts_dir
    settings = settings_cls(**overrides)
    local = settings.use_local_stores
    manifest = Path(settings.artifacts_dir) / "export_manifest.json"
    if settings.datasets_dir is None and not manifest.exists():
        raise SystemExit(
            f"No trained model in {settings.artifacts_dir}. Train one first, for example:\n\n"
            "    veyra-download --dataset synthetic-customer --output-dir data/demo\n"
            "    veyra-train --data-dir data/demo --artifacts-dir artifacts\n\n"
            "or pass --artifacts-dir."
        )
    mode = "in-process Redis and Qdrant" if local else "external Redis and Qdrant"
    print(
        f"[veyra-serve] {settings.artifacts_dir} with {mode} on http://{args.host}:{args.port}",
        flush=True,
    )
    uvicorn(create_app(settings), host=args.host, port=args.port, workers=1)
