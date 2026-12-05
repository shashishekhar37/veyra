"""Console scripts turn missing extras and a missing OpenMP runtime into instructions."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from veyra import cli

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_blocked(blocked: set[str], code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter where ``blocked`` top-level modules cannot import."""
    blocker = f"""
import importlib.abc, sys
BLOCKED = {sorted(blocked)!r}
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=fullname)
        return None
sys.meta_path.insert(0, _Block())
"""
    return subprocess.run(
        [sys.executable, "-c", blocker + textwrap.dedent(code)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_download_without_train_extra_names_the_extra() -> None:
    result = _run_blocked(
        {"polars", "duckdb", "torch"},
        """
        import sys
        sys.argv = ["veyra-download", "--help"]
        from veyra.cli import download
        download()
        """,
    )
    assert result.returncode == 1
    assert 'pip install "veyra-recsys[train]"' in result.stderr
    assert "Traceback" not in result.stderr


def test_serve_without_serve_extra_names_the_extra() -> None:
    result = _run_blocked(
        {"fastapi", "uvicorn"},
        """
        from veyra.cli import serve
        serve(["--artifacts-dir", "artifacts"])
        """,
    )
    assert result.returncode == 1
    assert 'pip install "veyra-recsys[serve]"' in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_libomp_explains_brew_install(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_import(name: str) -> None:
        raise OSError("dlopen(lib_lightgbm.dylib, 0x0006): Library not loaded: @rpath/libomp.dylib")

    monkeypatch.setattr(cli.importlib, "import_module", broken_import)
    with pytest.raises(SystemExit) as exc:
        cli.train()
    assert "brew install libomp" in str(exc.value)


def test_serve_without_trained_model_says_how_to_train(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.serve(["--artifacts-dir", str(tmp_path)])
    assert "veyra-train" in str(exc.value)


def test_serve_picks_local_stores_unless_store_urls_are_set(
    trained_artifacts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    import veyra.serve.main

    seen: dict[str, Any] = {}

    def fake_create_app(settings: Any) -> str:
        seen["settings"] = settings
        return "app"

    monkeypatch.setattr(veyra.serve.main, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(kwargs))
    for var in ("VEYRA_REDIS_URL", "VEYRA_QDRANT_URL", "VEYRA_USE_LOCAL_STORES"):
        monkeypatch.delenv(var, raising=False)

    cli.serve(["--artifacts-dir", str(trained_artifacts), "--port", "9123"])
    assert seen["settings"].use_local_stores is True
    assert seen["host"] == "127.0.0.1" and seen["port"] == 9123

    monkeypatch.setenv("VEYRA_QDRANT_URL", "http://qdrant:6333")
    cli.serve(["--artifacts-dir", str(trained_artifacts)])
    assert seen["settings"].use_local_stores is False


def test_console_scripts_point_at_the_cli() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text()
    for name in ("download", "train", "serve", "seed"):
        assert f'veyra-{name} = "veyra.cli:{name}"' in text
    assert os.path.exists(REPO_ROOT / "src" / "veyra" / "serve" / "main.py")
