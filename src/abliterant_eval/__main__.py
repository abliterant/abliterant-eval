"""Allow invoking the CLI via `python -m abliterant_eval`."""

from __future__ import annotations

from abliterant_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
