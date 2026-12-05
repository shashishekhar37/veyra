"""Alias of ``veyra.serve.seed`` (moved in 0.1.1): ``python -m services.api.seed`` still works."""

from veyra.serve.seed import main

if __name__ == "__main__":
    raise SystemExit(main())
