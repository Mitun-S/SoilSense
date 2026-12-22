"""The checks promised in Stage 1 that need more than one held-out score. Training homes only.

  new division   leave one division out: does it work where it has never seen a bill?
  ahead in time  fit on earlier bills, score the last three billing months
  dust           does the dust layer lower error, and what dust rate do the bills support?
  rupees         what the energy error means on the monthly bill

They use whichever model the comparison kept (reports/<mode>/challenge.json), with its settings fixed.

    python -m soilsense.deep_checks [--synthetic]
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from . import audit, clean, features, io, schema
from . import economics as eco
from .bayes import BayesCalibration
from .challenger import Challenger, home_view, load_train, ppk_of
from .config import RunPaths, cfg
from .models import SoilSenseModel, _fit_one, _predict, _xy, physics_bounds, wape

MIN_BILLS, MIN_HOMES = 20, 5
DRY_MONTHS = (11, 12, 1, 2, 3)
QUICK_BAYES = dict(chains=2, warmup=500, draws=500, ess_min=100)   # refitted for every split, so shorter chains


def fit_predict(first: SoilSenseModel, params: dict | None, train: pd.DataFrame, test: pd.DataFrame, quick: dict | None = None) -> pd.DataFrame:
    """Fit the kept model on `train` homes or bills and estimate `test`. params=None means the first model."""
    b = BayesCalibration(quick or QUICK_BAYES).fit(train)
    dtr, dte = (first._train_rows(home_view(b.transform(x))) for x in (train, test))
    if params is None:
        m = _fit_one(_xy(dtr, first.cols_full), dtr[schema.TARGET].to_numpy(float), dtr[schema.ID].astype(str).to_numpy(), first.objective, first.params)
        g = physics_bounds(dte, _predict(m, _xy(dte, first.cols_full), first.objective))
    else:
        g = Challenger(first, 1, 2).fit(dtr, params=params).predict(dte)["p50"].to_numpy()
    days = dte["bill_days"] * dte["install_frac"]
    return pd.DataFrame({"home": dte[schema.ID].astype(str), "division": dte["division"].astype(str), "y": dte[schema.TARGET].astype(float), "g": g,
                         "thumb": 4.0 * days * dte["kwp_clean"], "physics": 0.92 * ppk_of(dte)})


def _scores(o: pd.DataFrame) -> dict:
    return {"homes": int(o["home"].nunique()), "bills": int(len(o)), **{k: round(wape(o["y"], o[c]), 4) for k, c in
            (("model", "g"), ("physics", "physics"), ("thumb", "thumb"))}}


def new_division(first, params, train: pd.DataFrame, quick=None) -> dict:
    div = train["division"].astype(str)
    usable = [k for k, g in train[train["install_frac"] > 0].groupby(div) if g[schema.ID].nunique() >= MIN_HOMES and len(g) >= MIN_BILLS]
    parts = joblib.Parallel(n_jobs=3)(joblib.delayed(fit_predict)(first, params, train[div != k], train[div == k], quick) for k in usable)
    each = [{"division": k, **_scores(p)} for k, p in zip(usable, parts) if len(p) >= MIN_BILLS]
    return {"pooled": _scores(pd.concat(parts)), "divisions": len(each), "beats_physics_in": sum(r["model"] < r["physics"] for r in each),
            "beats_thumb_in": sum(r["model"] < r["thumb"] for r in each), "each": each}


def ahead_in_time(first, params, cleaned: pd.DataFrame, months: int = 3, quick=None) -> dict:
    """Earlier bills of these homes are known; the last `months` billing months are not. Home-level inputs for
    the fit are rebuilt from the earlier bills only."""
    period = cleaned[schema.POSTING].dt.to_period("M")
    last = sorted(period.dropna().unique())[-months:]
    early, late = cleaned[period < last[0]], period >= last[0]
    season = features.seasonal_index([early])
    tr, te = features.build(early, season), features.build(cleaned, season)[late.to_numpy()]
    if len(first._train_rows(tr)) < 300:
        return {"skipped": "too few earlier solar bills"}
    return {"scored_months": [str(p) for p in last], "earlier_solar_bills": int(len(first._train_rows(tr))), **_scores(fit_predict(first, params, tr, te, quick))}


def dust(first: SoilSenseModel, cleaned: pd.DataFrame, season: pd.Series) -> dict:
    """Same learner and folds with the dust layer switched off, then the dust rate the bills themselves support."""
    off = cleaned.copy()
    off["phys_soiled"] = off["phys_clean"]
    off["phys_post"] = off["phys_clean"] * off["install_frac"]
    off["soil_loss_mean"] = 0.0
    cols = [c for c in first.cols_full if c not in features.BAYES_FEATURES]
    res, keep = {}, {}
    for name, frame in (("with", cleaned), ("without", off)):
        d = first._train_rows(features.build(frame, season))
        y = d[schema.TARGET].to_numpy(float)
        p = physics_bounds(d, first._cv_preds(d, cols, first.objective, first.params))
        dry = d["bill_month"].isin(DRY_MONTHS).to_numpy()
        res[name] = {"model": round(wape(y, p), 4), "physics": round(wape(y, 0.92 * ppk_of(d)), 4),
                     "model_dry": round(wape(y[dry], p[dry]), 4) if dry.sum() >= MIN_BILLS else None,
                     "physics_dry": round(wape(y[dry], 0.92 * ppk_of(d)[dry]), 4) if dry.sum() >= MIN_BILLS else None}
        keep[name] = d
    d = keep["with"]
    d = d[(d["phys_clean"] > 1) & (d["install_frac"] > 0.5)]
    loss = (1 - d["phys_soiled"] / d["phys_clean"]).clip(0, 0.5)
    ratio = np.log(d[schema.TARGET] / (d["phys_clean"] * d["install_frac"] * d["kwp_clean"]))
    dry = d["bill_month"].isin(DRY_MONTHS)
    out = {"on_off": res, "dry_season_bills": int(dry.sum()), "dry_season_homes": int(d.loc[dry, schema.ID].nunique()), "rates": []}
    grid, rng = np.round(np.arange(0, 3.01, 0.25), 2), np.random.default_rng(cfg()["seed"])
    base = cfg()["soiling"]["rate_by_class"]
    for cls, g in d.groupby("soil_class", observed=True):
        n_home = g[schema.ID].nunique()
        if n_home < MIN_HOMES or len(g) < 60:
            continue
        ids, inv = np.unique(g[schema.ID].astype(str), return_inverse=True)
        sse = np.empty((len(grid), len(ids)))
        for i, m in enumerate(grid):               # a home's own level drops out; only month-to-month shape counts
            r = pd.Series((ratio[g.index] - np.log(1 - m * loss[g.index].clip(upper=0.3))).to_numpy())
            r = (r - r.groupby(inv).transform("mean")).clip(-0.5, 0.5)
            sse[i] = np.bincount(inv, r.to_numpy() ** 2, len(ids))
        w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=500).T
        best = grid[np.argmin(sse @ w, axis=0)]
        lo, hi = np.quantile(best, [0.05, 0.95])
        rate = float(base.get(str(cls), 0.002))
        out["rates"].append({"class": str(cls), "homes": int(n_home), "bills": int(len(g)), "assumed_rate": rate,
                             "supported_rate": round(rate * float(grid[np.argmin(sse.sum(axis=1))]), 5), "ci90": [round(rate * lo, 5), round(rate * hi, 5)],
                             "clear": bool(hi - lo <= 1.0)})
    dw, dn = res["with"]["model_dry"], res["without"]["model_dry"]
    if out["dry_season_bills"] < 100 or dw is None:
        out["verdict"] = "cannot tell"
    else:
        out["verdict"] = "helps" if dw < dn - 0.002 else ("hurts" if dw > dn + 0.002 else "no clear difference")
    return out


def rupees(oof: pd.DataFrame, col: str) -> dict:
    """The energy-charge saving on each bill, re-worked with estimated instead of metered generation."""
    def saving(g):
        use = (oof["imp"] - oof["exp"] + g).clip(lower=0)
        left = (use - g).clip(lower=0)
        return np.array([eco.energy_charge(u) - eco.energy_charge(b) for u, b in zip(use, left)])

    true = saving(oof["y"])
    out = {"bills": int(len(oof)), "mean_saving": round(float(true.mean()), 0)}
    for name, c in (("model", col), ("physics", "physics"), ("thumb", "thumb")):
        err = saving(oof[c]) - true
        out[name] = {"median_abs": round(float(np.median(np.abs(err))), 0), "mean_abs": round(float(np.abs(err).mean()), 0),
                     "within_50": round(float(np.mean(np.abs(err) <= 50)), 4), "total_bias": round(float(err.sum() / true.sum()), 4)}
    return out


def run(paths: RunPaths, quick: dict | None = None) -> dict:
    first = joblib.load(paths.artifacts / "model.joblib")
    ch = json.loads((paths.reports / "challenge.json").read_text(encoding="utf-8"))
    params = ch["settings"] if ch["adopted"] else None
    fl = audit.load_flags(paths)
    cleaned = clean.run(io.load_split(paths, "train"), lag_days=int(fl["install_lag_days"]), cumulative_gaps=bool(fl.get("cumulative_gaps", True)))
    train = load_train(paths)
    oof = pd.concat([pd.read_parquet(f) for f in sorted((paths.artifacts / "challenge").glob(f"fold_*_{ch['stamp']}.parquet"))])
    out = {"model": "second" if params else "first", "rupees": rupees(oof, "second" if params else "first")}
    print("  rupees: done")
    out["dust"] = dust(first, cleaned, features.seasonal_index([cleaned]))
    print("  dust: done")
    out["ahead_in_time"] = ahead_in_time(first, params, cleaned, quick=quick)
    print("  ahead in time: done")
    out["new_division"] = new_division(first, params, train, quick)
    print("  new division: done")
    (paths.reports / "deep_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    run(RunPaths("synthetic" if ap.parse_args().synthetic else "real"))
