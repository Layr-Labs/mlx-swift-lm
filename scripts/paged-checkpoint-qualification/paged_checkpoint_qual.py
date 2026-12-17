#!/usr/bin/env python3
"""Paged KV / SSD checkpoint qualification harness (W2-08)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pcq.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
