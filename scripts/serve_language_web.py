#!/usr/bin/env python3
"""Standalone launcher for the NeuroGenesis V2 Acoustic Language Report & Live Lab server."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from ng.v2.language_web import main

if __name__ == "__main__":
    main()
