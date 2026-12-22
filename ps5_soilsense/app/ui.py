"""Look and data access shared by the pages. Everything here is an aggregate, a public number or a simulated home."""
import plotly.graph_objects as go
import streamlit as st

from soilsense import advisor, facts
from soilsense.config import RunPaths

DEEP, TEAL, TINT, AMBER, SLATE, GREY, RED = "#0B3B3A", "#0F766E", "#CFE6E2", "#F59E0B", "#475569", "#A3B1B8", "#B91C1C"
MONTHS = facts.MONTHS
CSS = """<style>
.block-container {max-width: 1240px; padding-top: 4.2rem;}
h1 {font-family: Cambria, Georgia, serif; letter-spacing: -0.01em;}
.answer {background:#0B3B3A; color:#fff; border-radius:14px; padding:1.25rem 1.5rem; margin-bottom:.9rem;}
.answer .big {font-family:Cambria, Georgia, serif; font-size:2.3rem; font-weight:700; line-height:1.15;}
.answer .why {color:#CFE6E2; font-size:1.05rem; margin-top:.35rem;}
[data-testid="stMetricValue"] {font-family:Cambria, Georgia, serif; color:#0F766E; font-size:1.75rem;}
[data-testid="stMetricLabel"] p {color:#475569; font-size:.95rem;}
[data-testid="stMetricValue"] div, [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {white-space:normal; overflow:visible; text-overflow:clip;}
[data-testid="stToggle"] p, [data-testid="stCheckbox"] p {white-space:normal;}
@media (max-width:1100px) {[data-testid="stMetricValue"] {font-size:1.35rem;} .answer .big {font-size:1.9rem;}}
@media (max-width:640px) {.block-container {padding-left:1rem; padding-right:1rem;} h1 {font-size:1.9rem !important;}}
</style>"""


APP = """<script>(()=>{const h=window.parent.document.head;if(h.querySelector('link[rel=manifest]'))return;
for(const [r,u] of [['manifest','app/static/manifest.json'],['apple-touch-icon','app/static/icon-192.png']]){const l=document.createElement('link');l.rel=r;l.href='/'+u;h.append(l)}
const m=document.createElement('meta');m.name='theme-color';m.content='#0B3B3A';h.append(m)})()</script>"""


def header() -> None:
    advisor.seed_demo()
    st.html(CSS)
    st.html(APP, unsafe_allow_javascript=True)      # lets a browser install the page as an app with its own icon
    if advisor.app_mode() == "synthetic":
        st.caption("**Weather, tariff and subsidy are real.** The calculator uses only these unless you switch on the sample bills. The solar desk and the scores use simulated homes here, because real bills must stay private.")


@st.cache_data(show_spinner=False)
def summary(mode: str) -> dict | None:
    return advisor.read_json(RunPaths(mode).app / "summary.json")


@st.cache_data(show_spinner="Reading the results…")
def all_facts(mode: str) -> dict:
    return facts.load(mode)


def need_summary() -> dict:
    s = summary(advisor.app_mode())
    if s is None:
        st.info("This page needs one pipeline run first. In PowerShell, from ps5_soilsense: `.\\run_all.ps1 -Synthetic`")
        st.stop()
    return s


def style(fig: go.Figure, height: int = 360, y: str = "", legend: bool = True, left: int = 58, bottom: int = 34) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=left, r=12, t=34 if legend else 10, b=bottom), showlegend=legend, hovermode="x unified",
                      font=dict(color=SLATE, size=14, family="Source Sans Pro, Segoe UI, sans-serif"), plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h", y=1.12, x=0, title=None))
    fig.update_xaxes(showgrid=False, linecolor=GREY, automargin=True)
    fig.update_yaxes(gridcolor="#E3ECEA", zeroline=False, automargin=True, title=dict(text=y, standoff=10))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
