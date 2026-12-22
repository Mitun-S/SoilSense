"""Held-out evaluation (report §14). Everything written here is an aggregate; groups under
MIN_GROUP rows are suppressed so that no figure or table can describe a single household.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import alerts, physics, schema
from .config import cfg
from .models import ABLATION_NAMES, MODEL_NAMES, wape

MIN_GROUP = 20
N_BOOT = 1000
SIZES = np.array([1, 2, 3, 4, 5, 6, 8, 10])


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def point_metrics(y: np.ndarray, p: np.ndarray, post: np.ndarray) -> dict:
    yp, pp = y[post], p[post]
    big = yp > cfg()["evaluation"]["mape_min_kwh"]
    return {
        "wape_all": _r(wape(y, p)),
        "wape_post_install": _r(wape(yp, pp)),
        "mbe_pct_post_install": _r((pp.sum() - yp.sum()) / yp.sum()) if yp.sum() > 0 else None,
        "rmse_kwh_post_install": _r(np.sqrt(np.mean((yp - pp) ** 2)), 2) if len(yp) else None,
        "mape_post_install_over_30kwh": _r(np.mean(np.abs(yp[big] - pp[big]) / yp[big])) if big.any() else None,
    }


def pinball(y, q, a) -> float:
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def interval_metrics(y, lo, mid, hi) -> dict:
    inside = (y >= lo) & (y <= hi)
    pb = {a: pinball(y, q, a) for a, q in ((0.1, lo), (0.5, mid), (0.9, hi))}
    return {
        "picp_p10_p90": _r(inside.mean()),
        "mpiw_kwh": _r(np.mean(hi - lo), 2),
        "mpiw_relative": _r(np.sum(hi - lo) / np.sum(y)) if np.sum(y) > 0 else None,
        "pinball": {str(a): _r(v, 3) for a, v in pb.items()},
        "crps_3q_approx_kwh": _r(2 * np.mean(list(pb.values())), 3),
        "reliability": {"nominal": [0.1, 0.5, 0.9],
                        "observed": [_r(np.mean(y <= lo)), _r(np.mean(y <= mid)), _r(np.mean(y <= hi))]},
    }


def segment_table(df: pd.DataFrame, by: str, models=("M0_thumb", "M1_physics", "M3_full")) -> list[dict]:
    rows = []
    for key, g in df[df["_post"]].groupby(by, observed=True):
        if len(g) < MIN_GROUP:
            continue
        row = {"segment": str(key), "rows": int(len(g))}
        for m in models:
            row[m] = _r(wape(g["_y"], g[m]))
        if "p10" in g:
            row["picp"] = _r(((g["_y"] >= g["p10"]) & (g["_y"] <= g["p90"])).mean())
        rows.append(row)
    return rows


def _right_size(annual_use: float, yield_per_kwp: float) -> float:
    if not np.isfinite(annual_use) or yield_per_kwp <= 0:
        return np.nan
    x = 0.9 * annual_use / yield_per_kwp
    return float(SIZES[np.argmin(np.abs(SIZES - max(x, 1)))])


def sizing_agreement(df: pd.DataFrame) -> dict:
    """Advice check promised in Stage 1: the size advised from estimated G must match the size true G gives."""
    w = cfg()["weather"]
    annual_cache: dict[str, float] = {}
    agree, within1, n = 0, 0, 0
    for _, g in df.groupby(schema.ID):
        post = g[g["_post"]]
        if post.empty or post["phys_post"].sum() <= 0:
            continue
        key = str(g["town_key"].iloc[0])
        if key not in annual_cache:
            d = physics.town_daily(key, w["start"], w["end"])
            annual_cache[key] = float(d["ac_soiled"].iloc[-365:].sum())
        res = {}
        for name, gen in (("true", g["_y"]), ("est", g["M3_full"])):
            use = g[schema.IMPORT] - g[schema.EXPORT] + gen
            annual_use = use.sum() / g["bill_days"].sum() * 365
            k = gen[g["_post"]].sum() / (post["phys_post"] * post["kwp_clean"]).sum()
            res[name] = _right_size(annual_use, annual_cache[key] * k)
        if np.isnan(res["true"]) or np.isnan(res["est"]):
            continue
        n += 1
        agree += res["true"] == res["est"]
        within1 += abs(res["true"] - res["est"]) <= 1
    return {"homes": n, "exact_agreement": _r(agree / n) if n else None, "within_1kw": _r(within1 / n) if n else None}


def bootstrap(d: pd.DataFrame, models: list[str], n_boot: int = N_BOOT) -> dict:
    """Resample whole homes (bills of one home move together) for 90% intervals and paired comparisons."""
    p = d[d["_post"]]
    homes = p[schema.ID].astype(str).to_numpy()
    uniq, inv = np.unique(homes, return_inverse=True)
    y = p["_y"].to_numpy(float)
    abs_err = {m: np.bincount(inv, np.abs(y - p[m].to_numpy(float)), len(uniq)) for m in models}
    tot = np.bincount(inv, y, len(uniq))
    inside = np.bincount(inv, ((y >= p["p10"]) & (y <= p["p90"])).astype(float), len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(cfg()["seed"])
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot).astype(float)
    den = w @ tot
    boot = {m: (w @ abs_err[m]) / den for m in models}
    out = {"homes": int(len(uniq)), "resamples": n_boot, "wape_ci90": {}, "m3_better_than": {}}
    for m in models:
        out["wape_ci90"][m] = [_r(np.quantile(boot[m], 0.05)), _r(np.quantile(boot[m], 0.95))]
    for m in models:
        if m == "M3_full":
            continue
        diff = boot[m] - boot["M3_full"]
        out["m3_better_than"][m] = {"share_of_resamples": _r(np.mean(diff > 0)),
                                    "wape_gain_ci90": [_r(np.quantile(diff, 0.05)), _r(np.quantile(diff, 0.95))]}
    picp = (w @ inside) / (w @ cnt)
    out["picp_ci90"] = [_r(np.quantile(picp, 0.05)), _r(np.quantile(picp, 0.95))]
    return out


def home_level(d: pd.DataFrame) -> dict:
    """What a household sees: its whole post-install total, estimated vs metered."""
    p = d[d["_post"]]
    g = p.groupby(schema.ID).agg(y=("_y", "sum"), m3=("M3_full", "sum"), m0=("M0_thumb", "sum"),
                                 bills=("_y", "size"))
    g = g[g["bills"] >= 2]
    rel3 = (g["m3"] / g["y"] - 1).abs()
    rel0 = (g["m0"] / g["y"] - 1).abs()
    return {"homes": int(len(g)), "median_abs_error_M3": _r(rel3.median()), "median_abs_error_M0": _r(rel0.median()),
            "within_10pct_M3": _r((rel3 <= 0.10).mean()), "within_10pct_M0": _r((rel0 <= 0.10).mean()),
            "within_20pct_M3": _r((rel3 <= 0.20).mean())}


def evaluate(df: pd.DataFrame, preds: pd.DataFrame, truth: pd.DataFrame | None = None) -> dict:
    d = df.join(preds, rsuffix="_pred")
    d["_y"] = d[schema.TARGET].to_numpy(float)
    d["_post"] = d["_y"] > 0
    y, post = d["_y"].to_numpy(), d["_post"].to_numpy()
    names = MODEL_NAMES + [a for a in ABLATION_NAMES if a in d.columns]
    ablation = {m: point_metrics(y, d[m].to_numpy(float), post) for m in names}
    inter = interval_metrics(y[post], d["p10"].to_numpy()[post], d["p50"].to_numpy()[post], d["p90"].to_numpy()[post])
    gate_acc = float((d["post_gate"].to_numpy(bool) == post).mean())
    c_true = d[schema.IMPORT] - d[schema.EXPORT] + d["_y"]
    cons = {"wape": _r(wape(c_true, d["consumption_hat"])),
            "wape_post_install": _r(wape(c_true[post], d["consumption_hat"][post]))}
    bands = pd.cut(d["kwp_clean"], [0, 1.5, 2.5, 3.5, 5.5, 100], labels=["~1 kW", "~2 kW", "~3 kW", "4-5 kW", ">5 kW"])
    d["capacity_band"] = bands
    d["since_install"] = np.where(d["install_frac"] < 0.999, "first (part) bill",
                                  np.where(d["months_since_install"] < 3, "months 1-3", "month 3+"))
    segments = {by: segment_table(d, by) for by in ("circle", "capacity_band", "phase_supply_type", "bill_month",
                                                    "kwp_source", "since_install")}
    monthly = []
    for m, g in d[d["_post"]].groupby("bill_month"):
        if len(g) >= MIN_GROUP:
            monthly.append({"month": int(m), "rows": int(len(g)),
                            **{k: _r(wape(g["_y"], g[k])) for k in ("M0_thumb", "M1_physics", "M1b_export_scaled", "M3_full")}})
    dp = d[d["_post"]].copy()
    dp["bin"] = pd.qcut(dp["M3_full"], q=10, duplicates="drop")
    calib = [{"pred_mean": _r(g["M3_full"].mean(), 1), "actual_mean": _r(g["_y"].mean(), 1), "rows": int(len(g))}
             for _, g in dp.groupby("bin", observed=True) if len(g) >= MIN_GROUP]
    resid = (dp["_y"] - dp["M3_full"]) / dp["_y"]
    flags = alerts.flag_homes(d)
    alert_block = {"homes_checked": int(len(flags)), "homes_flagged": int(flags["flagged"].sum()),
                   "homes_on_watch": int(flags["watch"].sum()) if len(flags) else 0,
                   "flag_share": _r(flags["flagged"].mean()) if len(flags) else None,
                   "rule": (f"watch: one bill with output per unit of expected sunlight "
                            f"{int(cfg()['alerts']['drop_threshold'] * 100)}% below the home's own level; "
                            f"alert: {cfg()['alerts']['consecutive_bills']} such bills in a row")}
    if truth is not None and "fault_from" in truth.columns:
        alert_block["against_injected_faults"] = alerts.score_against_truth(flags, truth)
    rule = cfg()["evaluation"]["pass_rule"]
    m3 = ablation["M3_full"]["wape_post_install"]
    beats = all(m3 < ablation[b]["wape_post_install"] for b in rule["beat_models"])
    halves = m3 <= 0.5 * ablation["M0_thumb"]["wape_post_install"]
    cover = rule["picp_low"] <= (inter["picp_p10_p90"] or 0) <= rule["picp_high"]
    return {
        "rows": int(len(d)), "post_install_rows": int(post.sum()), "homes": int(d[schema.ID].nunique()),
        "ablation": ablation, "bootstrap": bootstrap(d, [m for m in names if m in d.columns]),
        "intervals_M4": inter, "install_gate_accuracy": _r(gate_acc),
        "physics_bounds": {"clipped_low_share": _r(d.loc[post, "clipped_low"].mean()),
                           "clipped_high_share": _r(d.loc[post, "clipped_high"].mean())},
        "consumption": cons, "segments": segments, "monthly": monthly, "calibration_deciles": calib,
        "relative_residual_quantiles": {f"p{q}": _r(resid.quantile(q / 100)) for q in (5, 25, 50, 75, 95)},
        "home_level": home_level(d), "sizing_agreement": sizing_agreement(d), "alerts": alert_block,
        "pass_rule": {"beats_baselines": bool(beats), "halves_thumb_rule_error": bool(halves),
                      "coverage_in_band": bool(cover), "passed": bool(beats and halves and cover)},
    }
