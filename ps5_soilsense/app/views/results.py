import plotly.graph_objects as go
import streamlit as st
import ui

from soilsense import advisor, facts
from soilsense.facts import pct

ui.need_summary()
f = ui.all_facts(advisor.app_mode())
v = f["v"]
st.title("How well it works")
st.write(f"{f['homes']['val']} homes were kept out of all training. These scores come from their {v['post_install_rows']:,} bills after installation.")
m = st.columns(4)
m[0].metric("Our monthly error", pct(f["wape"]["M3_full"]))
m[1].metric("Thumb rule's error", pct(f["wape"]["M0_thumb"]))
m[2].metric("Bills inside our 8-in-10 range", pct(f["picp"], 0))
m[3].metric("Same size advice as the meter", pct(v["sizing_agreement"]["exact_agreement"], 0))

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Error, model by model")
    lad = f["ladder"]
    fig = go.Figure(go.Bar(x=[100 * w for _, w in lad], y=[k for k, _ in lad], orientation="h", text=[pct(w) for _, w in lad], textposition="outside",
                           cliponaxis=False, marker_color=[ui.AMBER] + [ui.GREY] * (len(lad) - 2) + [ui.TEAL], hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    ui.style(fig, 380, "", False, left=200)
    fig.update_xaxes(visible=False, range=[0, 115 * max(w for _, w in lad)])
    ui.show(fig)
with b:
    st.subheader("Error, month by month")
    x = [ui.MONTHS[r["month"] - 1] for r in v["monthly"]]
    fig = go.Figure()
    for key, name, color in (("M0_thumb", "Thumb rule", ui.AMBER), ("M1_physics", "Physics only", ui.GREY), ("M3_full", "SoilSense", ui.TEAL)):
        fig.add_scatter(x=x, y=[100 * r[key] for r in v["monthly"]], name=name, mode="lines", line=dict(color=color, width=3), hovertemplate="%{y:.1f}%")
    fig.update_yaxes(rangemode="tozero", ticksuffix="%")
    ui.show(ui.style(fig, 380))

st.subheader("What we promised, and what happened")
st.table({"Promise": [p["promise"] for p in f["promises"]], "Target": [p["target"] for p in f["promises"]],
          "Result": [p["result"] for p in f["promises"]], "": ["Met" if p["met"] else "Missed" for p in f["promises"]]})
for text in (facts.challenge_sentence(f), facts.bayes_sentence(f), facts.dust_sentence(f)):
    if text:
        st.write(text)
hard = facts.hard_tests(f)
if hard:
    st.subheader("Harder tests, on training homes")
    st.table({"Test": [h["test"] for h in hard], "How": [h["detail"] for h in hard], "Bills": [f"{h['bills']:,}" for h in hard],
              "SoilSense": [pct(h["model"]) for h in hard], "Physics only": [pct(h["physics"]) for h in hard], "Thumb rule": [pct(h["thumb"]) for h in hard]})
    r = f["deep"]["rupees"]
    st.write(f"**In rupees:** on half of the bills the monthly saving we work out is within ₹{r['model']['median_abs']:.0f} of the one the meter gives "
             f"(thumb rule: ₹{r['thumb']['median_abs']:.0f}).")
tw = f["twin_alerts"]
st.write(f"**Fault alerts** were tested on {tw['homes']} simulated homes with {tw['faulty_homes']} planted faults. Watch caught "
         f"{tw['watch']['true_positive']} with {tw['watch']['false_positive']} false alarms; alert caught {tw['alert']['true_positive']} "
         f"with {tw['alert']['false_positive']}.")
