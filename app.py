"""Unified offline Streamlit portal: THE FIRELINE (Core Mission 01 + Bonus Mission 01: THE BLACKOUT).

Launch from repository root (100% offline):
    python -m streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

st.set_page_config(
    page_title="THE FIRELINE — Unified Command Portal",
    page_icon=":material/local_fire_department:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state["_fireline_unified_portal"] = True

pages = [
    st.Page(
        str(REPO_ROOT / "app_pages" / "overview.py"),
        title="Mission control",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        str(REPO_ROOT / "app_pages" / "core_fireline.py"),
        title="Core — THE FIRELINE",
        icon=":material/local_fire_department:",
    ),
    st.Page(
        str(REPO_ROOT / "app_pages" / "bonus_blackout.py"),
        title="Bonus — THE BLACKOUT",
        icon=":material/visibility_off:",
    ),
]

st.sidebar.title(":material/local_fire_department: THE FIRELINE")
st.sidebar.caption("OOTY HACKS 2026 · Unified Offline Platform\n64 × 64 grid · 100 m cells · 10-min intervals")

nav = st.navigation(pages)
nav.run()
