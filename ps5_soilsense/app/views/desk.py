import calendar

import plotly.graph_objects as go
import streamlit as st
import ui

from soilsense import advisor
from soilsense.config import locations
from soilsense.facts import inr

s = ui.need_summary()
st.title("Solar desk")
faults, export, levels, leads = st.tabs(["Fault alerts", "Export next month", "How divisions perform", "Who to approach"])

with faults:
    rows = advisor.demo_alerts()
    if not rows:
        st.info("Run the synthetic pipeline once to fill the demo list: `.\\run_all.ps1 -Synthetic`")
    else:
        a, b = st.columns([1, 1.25], gap="large")
        with a:
            alert = sum(r["status"] == "Alert" for r in rows)
            m = st.columns(2)
            m[0].metric("Call now", alert)
            m[1].metric("Watch", len(rows) - alert)
            st.caption("Simulated homes with planted faults, so no real household is shown.")
            pick = st.radio("Homes", range(len(rows)), label_visibility="collapsed",
                            format_func=lambda i: f"{rows[i]['home']}  ·  {rows[i]['status']}  ·  {rows[i]['kwp']} kW  ·  "
                                                  f"down {100 * rows[i]['drop']:.0f}%")
        r = rows[pick]
        with b:
            st.subheader(f"{r['home']}, {r['division'].split(',')[-1].strip().title()}")
            x = [f"{calendar.month_abbr[int(h['date'][5:7])]} bill" for h in r["history"]]
            low = [h["made"] < 0.75 * h["expected"] for h in r["history"]]
            fig = go.Figure()
            fig.add_bar(x=x, y=[h["made"] for h in r["history"]], marker_color=[ui.RED if z else ui.TEAL for z in low], name="Made",
                        showlegend=False, hovertemplate="made %{y:.0f}", width=0.5)
            fig.add_scatter(x=x, y=[h["expected"] for h in r["history"]], mode="lines+markers", line=dict(color=ui.AMBER, width=3),
                            name="Expected from this home in that weather", hovertemplate="expected %{y:.0f}")
            ui.show(ui.style(fig, 320, "units on the bill"))
            step = ("Two low bills in a row. Call the home or its vendor and book a check."
                    if r["status"] == "Alert" else "One low bill so far. Wait for the next bill before calling.")
            st.write(f"**Next step:** {step}")
            st.caption(f"Low since the bill of {r['low_since']}. Red bars are more than 25% below this home's own earlier level. "
                       "An alert never changes a bill or cuts supply.")

with export:
    f = s["export_forecast"]
    st.subheader(f"Units rooftop homes should export in {calendar.month_name[f['month']]}")
    divs = sorted(f["by_division"], key=lambda r: -r["exp_p50"])
    subs = f["by_sub_division"]
    total = sum(r["exp_p50"] for r in divs)
    m = st.columns(3)
    m[0].metric("Most likely, all divisions", f"{total / 1000:,.0f} thousand")
    m[1].metric("Homes counted", f"{sum(r['homes'] for r in divs):,}")
    m[2].metric("Solar capacity", f"{sum(r['kwp_total'] for r in divs) / 1000:,.1f} MW")
    level = st.segmented_control("Show", ["Divisions", "Sub-divisions"], default="Divisions") or "Divisions"
    rows, key = (divs, "division") if level == "Divisions" else (sorted(subs, key=lambda r: -r["exp_p50"])[:20], "sub_division")
    names = [str(r[key]) for r in rows]
    fig = go.Figure(go.Bar(
        y=names, x=[r["exp_p50"] for r in rows], orientation="h", marker_color="#7DB8B1", showlegend=False,
        error_x=dict(type="data", symmetric=False, array=[r["exp_p90"] - r["exp_p50"] for r in rows],
                     arrayminus=[r["exp_p50"] - r["exp_p10"] for r in rows], color=ui.SLATE, thickness=1.5),
        customdata=[[r["homes"], r["exp_p10"], r["exp_p90"]] for r in rows],
        hovertemplate="%{x:,.0f} units (%{customdata[1]:,.0f} to %{customdata[2]:,.0f}), %{customdata[0]} homes<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    ui.style(fig, 70 + 27 * len(rows), "", False, left=30 + 8 * max(map(len, names)), bottom=52).update_layout(hovermode="closest")
    fig.update_xaxes(title="units", showgrid=True, gridcolor="#E3ECEA")
    ui.show(fig)
    st.caption("Lines show the low and high ends. Homes in the released sample only. Groups under five homes are left out."
               + ("" if level == "Divisions" else " The 20 largest are shown."))

with levels:
    st.subheader("Output on the meter against what the weather allows")
    b = s["bayes"]
    if not b.get("mu_div"):
        st.info("No division levels in this run.")
    else:
        items = sorted(b["mu_div"].items(), key=lambda kv: kv[1])
        ci = b["mu_div_ci90"]
        fig = go.Figure(go.Scatter(
            x=[100 * v for _, v in items], y=[k for k, _ in items], mode="markers", marker=dict(size=12, color=ui.TEAL), showlegend=False,
            error_x=dict(type="data", symmetric=False, array=[100 * (ci[k][1] - v) for k, v in items],
                         arrayminus=[100 * (v - ci[k][0]) for k, v in items], color=ui.GREY, thickness=2),
            hovertemplate="%{x:.0f}%<extra></extra>"))
        ui.style(fig, 70 + 28 * len(items), "", False, left=30 + 8 * max(len(k) for k, _ in items), bottom=52).update_layout(hovermode="closest")
        fig.update_xaxes(title="% of the weather-based output", showgrid=True, gridcolor="#E3ECEA")
        ui.show(fig)
        st.caption("Dots are the model's best estimate, lines its 90% range. Where ranges overlap, the difference may be chance.")

with leads:
    st.subheader("Which homes gain most from solar")
    town = st.selectbox("Town", locations()["calculator_towns"], format_func=lambda t: t.replace("_", " ").title())
    rows = []
    for units in (75, 100, 150, 200, 250, 300, 400, 600):
        a = advisor.advise(town, units, s["bayes"] if advisor.app_mode() == "real" else None)
        k = a["recommended_kw"]
        z = a["sizes"][k]
        rows.append({"Units a month": units, "Best size": f"{k} kW", "You pay": inr(z["net_cost"]), "Saves in a year": z["savings_inr"]["p50"],
                     "Saved in 5 years, after cost": 5 * z["savings_inr"]["p50"] - z["net_cost"]})
    rows.sort(key=lambda r: -r["Saved in 5 years, after cost"])
    st.table({c: [inr(r[c]) if c.startswith("Save") else str(r[c]) for r in rows] for c in rows[0]})
    st.caption("Ranked by what a family keeps after five years. The released data has no bills from homes without solar, so this ranks "
               "levels of use, not people. A DISCOM can match it to its own billing list.")
