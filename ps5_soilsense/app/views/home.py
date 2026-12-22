import datetime

import plotly.graph_objects as go
import streamlit as st
import summary_pdf
import ui

from soilsense import advisor
from soilsense import economics as eco
from soilsense.config import locations, tariff
from soilsense.facts import inr

st.title("What will solar really do on my roof?")
left, right = st.columns([1, 2.35], gap="large")
summary = ui.summary(advisor.app_mode())
bayes = (summary or {}).get("bayes")

with left:
    towns = locations()["calculator_towns"]
    town = st.selectbox("Nearest town", towns, format_func=lambda t: t.replace("_", " ").title())
    how = st.segmented_control("I know my", ["Units", "Energy charge (₹)"], default="Units")
    if how == "Energy charge (₹)":
        rupees = st.number_input("Energy charge on a usual monthly bill (₹)", 50, 20000, 1135, 50,
                                 help="The energy-charge line only, without the fixed charge and duty.")
        units = eco.units_from_energy_charge(rupees)
        st.caption(f"That is about {units:.0f} units a month.")
    else:
        units = st.number_input("Units used in a usual month", 20, 2500, 250, 10)
    roof = st.number_input("Roof without shade (sq ft)", 50, 5000, 500, 50, help="About 100 sq ft for each kW.")
    state = st.toggle("Include the Odisha subsidy", value=True, help="The state top-up is funded to March 2027.")
    sample = advisor.app_mode() == "synthetic"      # no real bills here, so the adjustment is a demonstration and starts off
    local = st.toggle("Adjust to sample bills (simulated)" if sample else "Adjust to local bills",
                      value=bool(bayes) and not sample and st.query_params.get("local") != "0", disabled=not bayes,
                      help="Shows how local meter readings would shift the answer. The bills used here are simulated." if sample
                      else "Scales the weather-based output to what solar meters in this area show.")

a = advisor.advise(town, units, bayes if local else None, roof, state)
rec = a["recommended_kw"]

with right:
    if rec == 0:
        st.warning("A 1 kW system needs about 100 sq ft without shade. This roof is too small.")
        st.stop()
    s, bigger = a["sizes"][rec], a["sizes"][rec + 1]
    extra, more = bigger["savings_inr"]["p50"] - s["savings_inr"]["p50"], bigger["net_cost"] - s["net_cost"]
    if a["roof_limits"]:
        why = f"Your use could support {a['best_kw']} kW, but this roof fits {rec} kW."
    elif bigger["unpaid_kwh_p50"] > 0:
        gain = f"save only {inr(extra)} more a year" if extra >= 1 else "save nothing more"
        why = (f"{rec + 1} kW would cost {inr(more)} more and {gain}. "
               f"{bigger['unpaid_kwh_p50']:,.0f} of its units would earn nothing.")
    else:
        why = f"{rec + 1} kW would cost {inr(more)} more and save {inr(extra)} more a year."
    if rec > 1 and a["sizes"][rec - 1]["net_cost"] >= s["net_cost"]:
        why += (f" {rec - 1} kW would cost {inr(a['sizes'][rec - 1]['net_cost'] - s['net_cost'])} more than this, "
                "because the subsidy covers more of the larger system.")
    st.html(f'<div class="answer"><div class="big">Buy {rec} kW</div><div class="why">{why}</div></div>')
    pay = s["payback_years"]

    def months(y: float) -> str:
        return "over 25 years" if y == float("inf") else (f"{12 * y:.0f} months" if y < 3 else f"{y:.1f} years")

    m = st.columns(4)
    m[0].metric("Saves in a year", inr(s["savings_inr"]["p50"]))
    m[0].caption(f"{inr(s['savings_inr']['p10'])} to {inr(s['savings_inr']['p90'])}")
    m[1].metric("Pays back in", months(pay["p50"]))
    short, long = months(pay["p90"]), months(pay["p10"])
    m[1].caption(f"{short.removesuffix(' months') if long.endswith('months') else short} to {long}")
    m[2].metric("You pay", inr(s["net_cost"]))
    m[2].caption(f"after {inr(s['subsidy'])} subsidy")
    m[3].metric("Units that earn nothing", f"{s['unpaid_kwh_p50']:,.0f}")
    m[3].caption("a year, beyond the 90% limit")

    st.subheader(f"Units a month from {rec} kW")
    lo, mid, hi = s["monthly_generation_p10"], s["monthly_generation_p50"], s["monthly_generation_p90"]
    fig = go.Figure()
    fig.add_scatter(x=ui.MONTHS, y=hi, mode="lines", line=dict(width=0), showlegend=False, name="High", hovertemplate="%{y:.0f}")
    fig.add_scatter(x=ui.MONTHS, y=lo, mode="lines", fill="tonexty", fillcolor="rgba(15,118,110,.18)", line=dict(width=0), name="8 chances in 10",
                    hovertemplate="%{y:.0f}")
    fig.add_scatter(x=ui.MONTHS, y=mid, mode="lines", line=dict(color=ui.TEAL, width=3), name="Most likely", hovertemplate="%{y:.0f}")
    fig.add_scatter(x=ui.MONTHS, y=[4 * rec * d for d in eco.DAYS], mode="lines", line=dict(color=ui.AMBER, width=2, dash="dash"),
                    name="Usual promise (4 a day per kW)", hovertemplate="%{y:.0f}")
    fig.update_yaxes(rangemode="tozero")
    ui.show(ui.style(fig, 320, "units"))
    if a["calibrated"]:
        q = summary["audit"]["H2_export_vs_generation"]["export_over_generation_quantiles"]
        st.caption(f"Solar homes in the {'simulated ' if sample else ''}bills export {100 * q['p50']:.0f}% of what they make; the middle half export "
                   f"{100 * q['p25']:.0f}% to {100 * q['p75']:.0f}%. The rest is used at home.")

st.subheader("Compare sizes")
sizes = sorted(a["sizes"])
st.table({"Size": [f"{k} kW" + (" (our advice)" if k == rec else "") for k in sizes],
          "You pay": [inr(a["sizes"][k]["net_cost"]) for k in sizes],
          "Saves in a year": [inr(a["sizes"][k]["savings_inr"]["p50"]) for k in sizes],
          "Pays back in": [months(a["sizes"][k]["payback_years"]["p50"]) for k in sizes],
          "Units made in a year": [f"{a['sizes'][k]['generation_kwh']['p50']:,.0f}" for k in sizes],
          "Units that earn nothing": [f"{a['sizes'][k]['unpaid_kwh_p50']:,.0f}" for k in sizes]})

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Cleaning")
    month = st.selectbox("Month", range(1, 13), index=0, format_func=lambda i: datetime.date(2000, i, 1).strftime("%B"))
    st.write(advisor.cleaning(a, month)["advice"])
with c2:
    st.subheader("Take it with you")
    st.write("A one-page summary to fill in and carry to your PM Surya Ghar application or a vendor.")
    st.download_button("Download the summary (PDF)", summary_pdf.build(a, roof), "SoilSense_summary.pdf", "application/pdf",
                       icon=":material/download:")

t = tariff()
with st.expander("Where these numbers come from"):
    st.markdown(f"""
- **Weather:** NASA POWER hourly data, 2010–2024. Clean panels facing south at latitude tilt.
- **Local adjustment:** {"output scaled to " + format(100 * a["level"], ".0f") + "% of the weather-based figure, learned from " + ("simulated bills." if sample else "solar meters.") if a["calibrated"] else "off. This is the weather-based figure."}
- **Tariff:** {t["energy_slabs"]["source"]}.
- **Credit rule:** {t["net_metering"]["source"]}. Yearly settlement; credit stops at 90% of a year's use.
- **Subsidy:** {t["subsidy"]["central"]["source"]}. State: {t["subsidy"]["state"]["source"]}.
- **System price:** {t["installed_cost"]["source"]}.
- **Our advice:** the size that leaves you with the most money after ten years, after what you pay.
- The same units are assumed every month. What you type is not stored.""")
