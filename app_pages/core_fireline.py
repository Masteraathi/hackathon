"""Wrapper page mounting the full 6-tab Core Mission — THE FIRELINE dashboard."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

runpy.run_path(str(SRC_DIR / "fireline" / "dashboard" / "app.py"), run_name="__main__")
