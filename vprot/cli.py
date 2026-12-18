"""Command-line entry point for vProt (`vprot` CLI)."""
from __future__ import annotations

from cudesign.cli import main

__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
