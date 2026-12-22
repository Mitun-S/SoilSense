"""SoilSense app. From ps5_soilsense:  streamlit run app/main.py

Set SOILSENSE_APP_MODE=synthetic to show the synthetic twin on a machine that also has the challenge results.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parents[1] / "src"))      # lets a web host run it straight from the repository
import ui  # noqa: E402

st.set_page_config(page_title="SoilSense", page_icon=str(Path(__file__).parent / "static" / "icon-192.png"), layout="wide")
ui.header()
st.navigation([
    st.Page("views/home.py", title="My home", icon=":material/home:", default=True),
    st.Page("views/desk.py", title="Solar desk", icon=":material/support_agent:"),
    st.Page("views/results.py", title="How well it works", icon=":material/fact_check:"),
    st.Page("views/card.py", title="Limits and data", icon=":material/shield:"),
], position="top").run()
