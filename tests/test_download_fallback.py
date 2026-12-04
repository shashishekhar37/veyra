"""Offline fallback must only replace a dataset on network failures, never hide real bugs."""

from __future__ import annotations

import urllib.error
from pathlib import Path
from typing import Any

import pytest

from veyra.data import download
from veyra.data.adapters.synthetic import SyntheticCustomerAdapter


class _FailingAdapter:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def prepare(self, *_: Any, **__: Any) -> Any:
        raise self.exc


@pytest.fixture()
def synthetic_called(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    calls: list[bool] = []

    def _fake_prepare(self: Any, *_: Any, **__: Any) -> str:
        calls.append(True)
        return "synthetic-manifest"

    monkeypatch.setattr(SyntheticCustomerAdapter, "prepare", _fake_prepare)
    return calls


@pytest.mark.parametrize(
    "exc",
    [urllib.error.URLError("no route to host"), TimeoutError("timed out"), ConnectionError()],
)
def test_network_errors_fall_back_to_synthetic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, synthetic_called: list[bool], exc: Exception
) -> None:
    monkeypatch.setattr(download, "get_adapter", lambda _name: _FailingAdapter(exc))
    result = download.prepare_dataset("movielens", tmp_path, allow_offline_fallback=True)
    assert result == "synthetic-manifest"
    assert synthetic_called


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad parquet column"),
        urllib.error.HTTPError("https://example.invalid", 404, "Not Found", None, None),  # type: ignore[arg-type]
    ],
)
def test_non_network_errors_are_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, synthetic_called: list[bool], exc: Exception
) -> None:
    monkeypatch.setattr(download, "get_adapter", lambda _name: _FailingAdapter(exc))
    with pytest.raises(type(exc)):
        download.prepare_dataset("movielens", tmp_path, allow_offline_fallback=True)
    assert not synthetic_called
