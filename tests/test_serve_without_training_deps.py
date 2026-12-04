"""The serving stack (veyra-recsys[serve]) must run without PyTorch, LightGBM or SciPy installed."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Simulates an environment where only `veyra-recsys[serve]` is installed
_BLOCKER = """
import importlib.abc
import sys

BLOCKED = {
    "torch", "lightgbm", "sklearn", "scipy", "onnx", "onnxmltools", "onnxscript", "polars", "duckdb"
}


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


sys.meta_path.insert(0, _Block())
"""


def _run(code: str) -> subprocess.CompletedProcess[str]:
    script = _BLOCKER + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_api_serves_requests_without_training_dependencies(trained_artifacts: Path) -> None:
    result = _run(
        f"""
        import asyncio
        import httpx
        from services.api.config import APISettings
        from services.api.main import create_app

        async def main():
            cfg = APISettings(
                artifacts_dir={str(trained_artifacts)!r},
                use_local_stores=True,
                timeout_ms=500.0,
                stream_worker_enabled=False,
            )
            app = create_app(cfg)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    body = (await c.get("/recommend/cust_00001?k=5&explore_eps=0")).json()
                    assert body["fallback_used"] is False, body
                    assert len(body["items"]) == 5, body
                    fb = await c.post("/feedback", json={{"entity_id": "u", "item_id": "x"}})
                    assert fb.status_code == 200, fb.text
                    worker = app.state.worker
                    await worker.ensure_group()
                    # The feedback event, plus the impression /recommend logs in the background
                    # if that write has finished by now
                    processed = await worker.process_once()
                    assert processed in (1, 2), processed
                    assert worker.events_processed == processed

            for mod in ("torch", "lightgbm", "sklearn", "scipy", "polars", "duckdb"):
                assert mod not in sys.modules, mod
            print("SERVE_OK")

        asyncio.run(main())
        """
    )
    assert result.returncode == 0, result.stderr
    assert "SERVE_OK" in result.stdout


def test_core_imports_and_helpful_error_for_training_classes() -> None:
    result = _run(
        """
        import veyra
        from veyra import RerankPipeline, evaluate_recommendations  # noqa: F401
        from veyra.models import build_ranker_features  # noqa: F401

        try:
            veyra.ContentVAE
        except ModuleNotFoundError as exc:
            assert 'pip install "veyra-recsys[train]"' in str(exc), exc
            print("HINT_OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "HINT_OK" in result.stdout
