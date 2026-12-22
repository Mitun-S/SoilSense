"""Numbers and verdicts for the deck and the technical note, read from the metrics files.

Both documents use this one module, so they always agree. Any sentence that makes a claim is chosen by the
numbers: a missed target is printed as missed.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from . import alerts, business, clean, io, physics, schema
from . import economics as eco
from .config import PKG_ROOT, RunPaths, cfg

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODEL_LABELS = {
    "M0_thumb": "Thumb rule (4 kWh/kW/day)",
    "M1b_export_scaled": "Export scaled up",
    "M1_physics": "Physics only",
    "M3a_bayes_inversion": "Bayesian inversion only",
    "M2_boost_bills_only": "Boosting: bill fields",
    "M2b_plus_baseline": "+ use before solar",
    "M2c_plus_physics": "+ physics per bill",
    "M3_full": "SoilSense (full)",
}


def pct(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def inr(x: float) -> str:
    """Indian digit grouping: 1234567 -> ₹12,34,567."""
    s = f"{abs(round(x)):d}"
    head, tail = s[:-3], s[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ("-" if x < 0 else "") + "₹" + ",".join([*parts, tail])


def _promises(v: dict, cv: dict) -> list[dict]:
    """What Stage 1 promised, and what the held-out homes say."""
    ab, m3 = v["ablation"], v["ablation"]["M3_full"]
    w3, w0, w1 = (ab[k]["wape_post_install"] for k in ("M3_full", "M0_thumb", "M1_physics"))
    mbe, picp = m3["mbe_pct_post_install"], v["intervals_M4"]["picp_p10_p90"]
    months = v["monthly"]
    won = sum(r["M3_full"] < r["M0_thumb"] and r["M3_full"] < r["M1_physics"] for r in months)
    rows = [
        ("Halve the thumb rule's monthly error", f"≤ {pct(0.5 * w0)}", pct(w3), w3 <= 0.5 * w0),
        ("At least 25% better than physics alone", f"≤ {pct(0.75 * w1)}", pct(w3), w3 <= 0.75 * w1),
        ("Beat both in every month", f"{len(months)} of {len(months)}", f"{won} of {len(months)}", won == len(months)),
        ("No systematic over-promise (mean bias)", "within ±3%", f"{100 * mbe:+.1f}%".replace("-", "−"), abs(mbe) <= 0.03),
        ("P10–P90 range holds 80% of bills", "75–85%", pct(picp), 0.75 <= picp <= 0.85),
        ("Bayesian sampler converged", "R-hat < 1.01, ESS > 400", "yes" if cv["bayes"].get("passed") else "no",
         bool(cv["bayes"].get("passed"))),
    ]
    return [{"promise": a, "target": b, "result": c, "met": bool(d)} for a, b, c, d in rows]


def _layer(v: dict, worse: str, better: str) -> dict:
    """Did adding a layer lower the error, and is the gain larger than the noise?"""
    ab, ci = v["ablation"], v["bootstrap"]["m3_better_than"]
    a, b = ab[worse]["wape_post_install"], ab[better]["wape_post_install"]
    share = ci.get(worse, {}).get("share_of_resamples") if better == "M3_full" else None
    return {"from": a, "to": b, "share": share, "clear": bool(share is not None and share >= 0.95 and b < a)}


def twin_alerts() -> dict:
    """Watch and alert scores on synthetic homes with injected faults that were not used to choose the rule."""
    paths = RunPaths("synthetic")
    warnings.filterwarnings("ignore")
    truth = pd.read_parquet(paths.data_dir / "consumer_truth.parquet")
    d = io.load_all(paths, verbose=False)
    test = d["test"].copy()
    test[schema.TARGET] = pd.read_parquet(paths.data_dir / "test_truth.parquet")[schema.TARGET].to_numpy()
    frames = [clean.run(x) for x in (d["val"], test)]
    return alerts.score_against_truth(pd.concat([alerts.flag_homes(f) for f in frames]), truth)


def example_home(units: float = 250.0, town: str = "bhubaneswar") -> dict:
    """The savings engine on one public example: clean panels, long-run weather, no bill data."""
    c = physics.monthly_climatology(town)
    plan = eco.household_plan(np.full(12, units), c["p50"].to_numpy(), c["p10"].to_numpy(), c["p90"].to_numpy())
    return {"units": units, "town": town.title(), **plan}


def load(mode: str) -> dict:
    paths = RunPaths(mode)
    m = json.loads((paths.reports / "metrics.json").read_text(encoding="utf-8"))
    p = json.loads((PKG_ROOT / cfg()["paths"]["reports"] / "physics_checks.json").read_text(encoding="utf-8"))
    v, cv, a = m["validation"], m["cv"], m["audit"]
    ab = v["ablation"]
    names = [k for k in MODEL_LABELS if k in ab]
    return {
        "mode": mode, "synthetic": mode != "real", "metrics": m, "physics": p, "v": v, "cv": cv, "audit": a,
        "homes": {k: m["data"]["consumers"][k] for k in ("train", "val", "test")},
        "bills": {k: m["data"]["rows"][k] for k in ("train", "val", "test")},
        "wape": {k: ab[k]["wape_post_install"] for k in ab},
        "ladder": [(MODEL_LABELS[k], ab[k]["wape_post_install"]) for k in names],
        "ci": v["bootstrap"]["wape_ci90"]["M3_full"], "picp": v["intervals_M4"]["picp_p10_p90"],
        "picp_ci": v["bootstrap"]["picp_ci90"], "promises": _promises(v, cv),
        "baseline_layer": _layer(v, "M2_boost_bills_only", "M2b_plus_baseline"),
        "bayes_layer": _layer(v, "M2c_plus_physics", "M3_full"),
        "bayes_used": bool(cv.get("bayes_used_in_model")),
        "clipped": (v["physics_bounds"]["clipped_low_share"] or 0) + (v["physics_bounds"]["clipped_high_share"] or 0),
        "thumb": p["thumb_rule_by_month_bhubaneswar"], "thumb_summary": p["thumb_rule_summary"],
        "l2": [abs(x["difference"]) for x in p["L2"]["same_sunlight_chain_check"].values()],
        "yields": p["annual_yield_p50_by_town"],
        "business": business.report(), "home": example_home(), "twin_alerts": twin_alerts(),
        "forecast": m["export_forecast"], "opened": v.get("times_validation_opened"),
    }


def bayes_sentence(f: dict) -> str:
    b = f["bayes_layer"]
    if not f["bayes_used"]:
        return "The Bayesian sampler did not pass its checks, so its outputs were left out of the final model."
    if b["clear"]:
        return (f"The Bayesian layer lowers error from {pct(b['from'])} to {pct(b['to'])}, "
                f"in {pct(b['share'], 0)} of resamples.")
    return (f"The Bayesian layer does not clearly lower error ({pct(b['from'])} without it, {pct(b['to'])} with it). "
            "We keep it because it explains district levels and self-use.")


def baseline_sentence(f: dict) -> str:
    b = f["baseline_layer"]
    verb = "cuts" if b["to"] < b["from"] else "does not cut"
    return f"On unseen homes, adding it {verb} error: {pct(b['from'])} without, {pct(b['to'])} with."
