"""Business case and impact arithmetic (deck slides 11-12). Every number comes with its assumptions.

    python -m soilsense.business      # prints the tables used in the deck and the note
"""
from __future__ import annotations

import json

import numpy as np

from .config import PKG_ROOT, cfg

# ₹ lakh, our company: MVP (8 weeks) then years 1-3
CASE = {
    "base": {"label": "All four TP Odisha DISCOMs from year 2",
             "cost": [9, 12, 20, 24], "revenue": [0, 12, 48, 60]},
    "late": {"label": "Three DISCOMs sign a year late",
             "cost": [9, 12, 20, 24], "revenue": [0, 12, 24, 60]},
    "two_only": {"label": "Only two DISCOMs ever sign",
                 "cost": [9, 12, 20, 24], "revenue": [0, 12, 24, 24]},
}
ASSUMPTIONS = [
    "Licence ₹12 lakh per DISCOM per year; add-ons (alerts, area export forecasts, cleaning advisor) from year 3.",
    "MVP: 8 weeks, two engineers and a designer, one small CPU server (~₹5,000/month).",
    "Costs grow with support and integration for each DISCOM; no outside funding assumed.",
]
MVP_MONTHS = 2


def irr(flows: list[float]) -> float | None:
    """Annual IRR by bisection (MVP counted as year 0)."""
    f = np.asarray(flows, float)

    def npv(r):
        return float(np.sum(f / (1 + r) ** np.arange(len(f))))

    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def payback_months(net: list[float]) -> float | None:
    """Months from MVP start until cumulative cash turns positive (flows spread evenly within each year)."""
    cum = net[0]
    months = MVP_MONTHS
    if cum >= 0:
        return float(months)
    for x in net[1:]:
        if cum + x >= 0 and x > 0:
            return months + 12 * (-cum / x)
        cum += x
        months += 12
    return None


def case(name: str) -> dict:
    c = CASE[name]
    net = [r - k for r, k in zip(c["revenue"], c["cost"])]
    roi = (sum(c["revenue"]) - sum(c["cost"])) / sum(c["cost"])
    r = irr(net)
    return {"scenario": c["label"], "cost": c["cost"], "revenue": c["revenue"], "net": net,
            "roi_3yr": round(roi, 3), "irr": None if r is None else round(r, 3),
            "payback_months": None if payback_months(net) is None else round(payback_months(net), 1)}


def impact() -> dict:
    """Slide 10-11 impact numbers, recomputed from their assumptions."""
    from . import economics as eco
    homes_sized = 10_000
    over = eco.net_cost(3) - eco.net_cost(2)
    subsidy_saved = eco.subsidy(3) - eco.subsidy(2)
    extra_homes, kw, yield_ = 5_000, 2, 1_281
    queries, minutes = 2_000, 40
    return {
        "money": {"value_inr_crore": round(homes_sized * over / 1e7, 1),
                  "assumption": f"{homes_sized:,} homes a year sized to use (2 kW, not 3 kW) pay ₹{over:,.0f} less each; "
                                f"public subsidy falls ₹{subsidy_saved:,.0f} each (₹{homes_sized * subsidy_saved / 1e7:.0f} Cr)."},
        "energy": {"value_mwh": round(extra_homes * kw * yield_ / 1000, 0),
                   "assumption": f"{extra_homes:,} extra homes a year adopt at {kw} kW x {yield_:,} kWh/kWp (Bhubaneswar P50)."},
        "time": {"value_hours_per_week": round(queries * minutes / 60 / 52, 1),
                 "assumption": f"{queries:,} solar-desk queries and disputes a year avoided x {minutes} minutes each."},
    }


def report() -> dict:
    out = {"cases": {k: case(k) for k in CASE}, "assumptions": ASSUMPTIONS, "impact": impact(),
           "mvp": {"weeks": 8, "cost_lakh": CASE["base"]["cost"][0],
                   "scope": "Calculator + DISCOM desk for one DISCOM on released bills, public weather and tariffs",
                   "plan": ["Weeks 1-2 data and physics", "Weeks 3-5 model and checks", "Weeks 6-8 app and pilot"]}}
    p = PKG_ROOT / cfg()["paths"]["reports"] / "business.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # the rupee sign on a Windows console
    r = report()
    for v in r["cases"].values():
        irr_txt = "n/a" if v["irr"] is None else f"{v['irr']:.0%}"
        print(f"{v['scenario']:<38} ROI {v['roi_3yr']:.0%}  IRR {irr_txt}  payback {v['payback_months']} months")
    for k, v in r["impact"].items():
        print(f"{k}: {v}")
