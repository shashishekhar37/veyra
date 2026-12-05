"""Compatibility alias: the API moved to ``veyra.serve`` in 0.1.1.

Kept so commands from 0.1.0 still work: ``uvicorn services.api.main:app`` and
``python -m services.api.seed``. New code should import ``veyra.serve``.
"""
