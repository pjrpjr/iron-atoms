"""Allow `python -m iron_atoms_core` execution."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
