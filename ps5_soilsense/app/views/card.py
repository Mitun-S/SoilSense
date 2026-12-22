import streamlit as st

from soilsense.config import PKG_ROOT

st.markdown((PKG_ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8"))
