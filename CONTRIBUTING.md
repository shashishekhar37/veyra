# Contributing to Veyra

Thanks for helping. Bug reports, docs fixes, new dataset adapters and benchmark
results on real data are all welcome.

## Development setup

```bash
make install        # creates .venv and installs veyra-recsys[dev]
make test           # ruff check . && pytest
```

Python 3.11+ is required. `make install` uses `uv` when available.

## Ground rules

- **Run `make test` before opening a PR.** CI runs the same checks on Python 3.11 and 3.12.
- **Keep splits temporal.** Never introduce random train/val/test splits; use `TemporalSplitter`.
- **Keep ONNX parity.** Changes to `UserTower`, `LightGBMRanker` or `build_ranker_features`
  must keep `tests/test_onnx_parity.py` passing (max absolute drift `< 1e-5`).
- **Keep features in one place.** Training and serving both call
  `veyra.models.features.build_ranker_features`; don't fork feature logic.
- **Type everything.** Public functions need type hints; data models use Pydantic v2.
- **Benchmarks must say what they ran on.** When you report numbers, include the
  dataset, its size, the split, the hardware and whether Redis/Qdrant were in-process.

## Adding a dataset adapter

1. Subclass `DatasetAdapter` in `src/veyra/data/adapters/`.
2. Emit the 3-file contract (`entities`, `items`, `events`) and call `DataContract.validate()`.
3. Register it in `src/veyra/data/adapters/__init__.py`.
4. Add a test using a tiny fixture in `tests/` (no network access in tests).
5. Document the dataset's license in the README table.

## Pull requests

- Keep PRs focused; one change per PR.
- Add or update tests for every behaviour change.
- Add a line under `## [Unreleased]` in `CHANGELOG.md`.

By contributing you agree that your contributions are licensed under the
Apache License 2.0.

## Diagrams

Architecture diagrams are Mermaid sources in `docs/diagrams/*.mmd`, rendered to the SVGs the
README shows (PyPI cannot render Mermaid). After changing a `.mmd` file, run
`python scripts/render_diagrams.py` (needs Chrome or Chromium) and commit both files.

## Releasing

Releases are fully automated by `.github/workflows/release.yml`; nobody tags by hand.

1. Set the new version in `pyproject.toml` (and `CITATION.cff`), and move the
   `[Unreleased]` entries in `CHANGELOG.md` under a heading for that version.
2. Push to `main`. Because `pyproject.toml` changed, the Release workflow starts by itself.
   You can also start it from **Actions → Release → Run workflow**.
3. The workflow runs the full CI suite on that commit, publishes `veyra-recsys` to PyPI, then
   creates the `vX.Y.Z` tag and a GitHub Release with the wheel and source archive.

A version that is already tagged or already on PyPI is skipped, so re-running the workflow
never publishes twice. PyPI never accepts the same version twice: to fix a release, bump the
version (for example 0.1.0 → 0.1.1).
