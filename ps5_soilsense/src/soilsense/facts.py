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
    "M3_v1": "SoilSense, first model",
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
    if not (paths.data_dir / "consumer_truth.parquet").exists():      # a fresh copy of the repository: use the shipped scores
        return json.loads((PKG_ROOT / "demo" / "twin_alerts.json").read_text(encoding="utf-8"))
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


def _read(path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load(mode: str) -> dict:
    paths = RunPaths(mode)
    m = json.loads((paths.reports / "metrics.json").read_text(encoding="utf-8"))
    p = json.loads((PKG_ROOT / cfg()["paths"]["reports"] / "physics_checks.json").read_text(encoding="utf-8"))
    v, cv, a = m["validation"], m["cv"], m["audit"]
    ab = v["ablation"]
    adopted = "M3_v1" in ab
    ch = _read(paths.reports / "challenge.json")
    before = _read(paths.reports.with_name(paths.reports.name + "_first") / "metrics.json") if adopted else None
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
        "bayes_layer": _layer(before["validation"] if before else v, "M2c_plus_physics", "M3_full"),
        "adopted": adopted, "challenge": ch, "deep": _read(paths.reports / "deep_checks.json"), "sensitivity": p.get("sensitivity") or {},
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


def seal_sentence(f: dict) -> str:
    n = f["opened"]
    if n == 1:
        return "The sealed homes were scored once, after the code was frozen."
    if n == 2 and f["adopted"]:
        return "The sealed homes were scored twice: once for each model, the second only after it had won on training homes."
    return f"The sealed homes have been scored {n} times; each opening is logged."


def challenge_sentence(f: dict) -> str:
    """The second model: what it was, how it did on training homes, and what the fixed rule decided."""
    c = f["challenge"]
    if not c:
        return ""
    tries = " It was our second attempt; the first did not meet the rule." if c.get("attempt", 1) > 1 else ""
    a, b, share = pct(c["first_wape"]), pct(c["second_wape"]), pct(c["share_of_resamples_better"], 0)
    if c["adopted"]:
        end = f" On the sealed homes: {pct(f['wape']['M3_v1'])} for the first, {pct(f['wape']['M3_full'])} for the second." if f["adopted"] else ""
        return f"A second model that learns only the solar used at home cut error on training homes from {a} to {b}, better in {share} of resamples, so it replaced the first.{tries}{end}"
    k = c["checks"]
    why = [t for t, ok in (("the gain was not certain enough", k["lower_error"]), ("its ranges were off target", k["coverage"]),
                           ("its bias was above 3%", k["bias"])) if not ok]
    return f"We trained a second, larger model. On training homes it scored {b} against {a} for the first, but {' and '.join(why)}, so by our fixed rule we kept the first.{tries}"


def hard_tests(f: dict) -> list[dict]:
    """Rows for the harder tests, all on training homes."""
    d, rows = f["deep"], []
    if not d:
        return rows
    n = d["new_division"]
    rows.append({"test": "A division never seen before", "detail": f"{n['divisions']} divisions, left out one at a time", **n["pooled"]})
    t = d["ahead_in_time"]
    if "skipped" not in t:
        rows.append({"test": "The next three months", "detail": "fitted on earlier bills only", **t})
    return rows


def dust_sentence(f: dict) -> str:
    d = (f["deep"] or {}).get("dust")
    if not d:
        return "Dust losses come from published models. We have not yet tested them separately on bills."
    on, off = d["on_off"]["with"], d["on_off"]["without"]
    if d["verdict"] == "cannot tell":
        n = d["dry_season_bills"]
        few = "No solar bills fall in the dry season, so the dust layer cannot be tested yet. " if n == 0 else f"Only {n} solar bills fall in the dry season, too few to test the dust layer. "
        return few + (f"Over all bills, error is {pct(on['model'])} with it and {pct(off['model'])} without.")
    word = {"helps": "lowers", "hurts": "raises"}.get(d["verdict"], "does not clearly change")
    return f"The dust layer {word} dry-season error: {pct(on['model_dry'])} with it, {pct(off['model_dry'])} without ({d['dry_season_bills']} bills)."


def misses(f: dict) -> list[dict]:
    """For every promise that was missed: how far off, what it means for a user, and what we do about it."""
    v, w, out = f["v"], f["wape"], []
    met = {p["promise"]: p["met"] for p in f["promises"]}
    def add(start: str, gap: str, meaning: str, action: str) -> None:
        if any(k.startswith(start) and not ok for k, ok in met.items()):
            out.append({"gap": gap, "meaning": meaning, "action": action})

    m3, m0, m1 = w["M3_full"], w["M0_thumb"], w["M1_physics"]
    add("Halve", f"Our error is {pct(m3)}; half the thumb rule's would be {pct(m0 / 2)}.",
        "The estimate is still the closer of the two." if m3 < m0 else "On these homes the thumb rule was no worse.",
        "The app shows the full range, and a pilot adds a year of bills to learn from.")
    add("At least 25%", f"Our error is {pct(m3)}; the target was {pct(0.75 * m1)}.",
        f"Bills improve on physics by {pct(1 - m3 / m1, 0)}, less than the 25% we aimed for." if m3 < m1 else "Bills did not improve on physics here.",
        "Most of the gap should close with more months per home, because each home then sets its own level.")
    lost = [MONTHS[r["month"] - 1] for r in v["monthly"] if not (r["M3_full"] < r["M0_thumb"] and r["M3_full"] < r["M1_physics"])]
    add("Beat both", f"We were not the best in {', '.join(lost)}.", "In those months a simpler rule was as close as ours.",
        "We show the error month by month, so nobody relies on a single average.")
    mbe = v["ablation"]["M3_full"]["mbe_pct_post_install"]
    add("No systematic", f"In total we {'over' if mbe > 0 else 'under'}-estimate by {abs(100 * mbe):.1f}%; the limit was 3%.",
        "A family would be promised slightly too much." if mbe > 0 else "A family would get slightly more than we promise, which is the safer side.",
        "Decisions use the low end of the range, not only the middle.")
    c = f["picp"]
    add("P10", f"The range holds {pct(c)} of bills; we aimed for 75% to 85%.",
        "Our ranges are wider than they need to be: safe, but less sharp." if c > 0.85 else "Bills fall outside the range more often than we say.",
        "The ranges are set again, circle by circle, each time new bills arrive.")
    add("Bayesian", "The sampler did not pass its own checks.", "Its results are not used in any number shown.", "The estimate runs without that layer.")
    return out
