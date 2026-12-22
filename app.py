"""Root Streamlit launcher: run `streamlit run app.py` offline."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import runpy  # noqa: E402

runpy.run_path(str(SRC_DIR / "fireline" / "dashboard" / "app.py"), run_name="__main__")
