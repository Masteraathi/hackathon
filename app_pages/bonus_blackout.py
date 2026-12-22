"""Wrapper page mounting the full 6-tab Bonus Mission — THE BLACKOUT dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fireline_blackout.dashboard.app import render_app  # noqa: E402

render_app(REPO_ROOT, configure_page=False)
