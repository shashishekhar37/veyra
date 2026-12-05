"""Alias of ``veyra.serve.main`` (moved in 0.1.1): ``uvicorn services.api.main:app`` still works."""

from veyra.serve.main import app, create_app

__all__ = ["app", "create_app"]
