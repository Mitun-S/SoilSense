"""One command, S1 -> S9: audit, physics checks, cleaning, features, Bayesian calibration, boosting,
conformal bands, sealed validation, test estimates, app artefacts and figures.

    python -m soilsense.pipeline --synthetic      # the synthetic twin (what CI and the demo use)
    python -m soilsense.pipeline                  # the challenge data (team machines only)

The terminal shows aggregate metrics only.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from importlib.metadata import version

import joblib
import pandas as pd

from . import (
    alerts,
    audit,
    clean,
    evaluate,
    features,
    figures,
    io,
    physics,
    schema,
    splits,
    synthetic,
    validate_physics,
)
from .config import PKG_ROOT, RunPaths, cfg, locations
from .models import SoilSenseModel, wape

MIN_GROUP_HOMES = 5


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in ("pandas", "numpy", "pvlib", "lightgbm", "optuna", "numpyro", "jax", "scikit-learn"):
        try:
            out[p] = version(p)
        except Exception:
            out[p] = "n/a"
    return out


def _prepare(data: dict[str, pd.DataFrame], lag: int, cumulative_gaps: bool = True):
    cleaned = {s: clean.run(d, lag_days=lag, cumulative_gaps=cumulative_gaps) for s, d in data.items()}
    season = features.seasonal_index(list(cleaned.values()))
    return {s: features.build(d, season) for s, d in cleaned.items()}, season


def export_forecast(model: SoilSenseModel, frames: list[pd.DataFrame], month: int) -> dict:
    """Next-month rooftop generation and export by sub-division and division (P10/P50/P90 weather years).

    Uses inputs only (capacity, place, recent self-use share), so it covers test homes too.
    Groups with fewer than five homes are not reported.
    """
    df = pd.concat(frames)
    last = df.sort_values(schema.POSTING).groupby(schema.ID).tail(1).copy()
    last = model.bayes.transform(last)
    clim = {k: physics.monthly_climatology(k) for k in locations()["calculator_towns"]}
    fallback = clim["bhubaneswar"]
    rows = []
    for _, r in last.iterrows():
        c = clim.get(str(r["town_key"]), fallback)
        base = r["bayes_mu"] * r["kwp_clean"]
        g = {q: base * c.loc[month, q] for q in ("p10", "p50", "p90")}
        rows.append({"sub_division": str(r["sub_division"]), "division": str(r["division"]),
                     "kwp": r["kwp_clean"], "phi": r["bayes_phi"], **{f"gen_{q}": v for q, v in g.items()},
                     **{f"exp_{q}": v * (1 - r["bayes_phi"]) for q, v in g.items()}})
    f = pd.DataFrame(rows)

    def agg(by: str) -> list[dict]:
        out = []
        for key, g in f.groupby(by):
            if len(g) < MIN_GROUP_HOMES:
                continue
            out.append({by: key, "homes": int(len(g)), "kwp_total": round(float(g["kwp"].sum()), 1),
                        **{c: round(float(g[c].sum()), 0) for c in g.columns if c.startswith(("gen_", "exp_"))}})
        return sorted(out, key=lambda x: -x["exp_p50"])

    return {"month": int(month), "by_sub_division": agg("sub_division"), "by_division": agg("division"),
            "note": "Sums of per-home P10/P90 (conservative band). Groups under 5 homes suppressed."}


def keep_first(paths: RunPaths) -> None:
    """Keep the first model's report untouched before a second one is written."""
    first = paths.reports.with_name(paths.reports.name + "_first")
    if not first.exists():
        shutil.copytree(paths.reports, first)


def run(mode: str, force_val: bool = False, trials: int | None = None, rehearse: bool = False,
        adopt: bool = False) -> dict | None:
    """rehearse=True runs every step end to end but scores a held-back slice of TRAIN homes in place of the
    validation split, so a code problem on new data shows up without spending the one look at validation."""
    t0 = time.time()
    paths = RunPaths(mode, tag="rehearsal" if rehearse else "").ensure()
    if adopt:
        ch = json.loads((paths.reports / "challenge.json").read_text(encoding="utf-8"))
        if not ch["adopted"]:
            print("The second model did not meet the adoption rule. The first model and its score stay; nothing was opened.")
            return None
        keep_first(paths)
        force_val = True
    timings: dict[str, float] = {}

    def tick(name: str, t: float) -> None:
        timings[name] = round(time.time() - t, 1)

    print(f"SoilSense pipeline - mode={mode}")
    if mode == "synthetic" and not synthetic.is_current(paths):
        synthetic.write(paths)

    t = time.time()
    print("[1/9] data audit (aggregates only)")
    audit_rep = audit.run(paths)
    flags = audit.load_flags(paths)
    tick("audit", t)

    t = time.time()
    print("[2/9] physics checks L0-L2 (public weather)")
    phys_checks = validate_physics.run()
    tick("physics_checks", t)

    t = time.time()
    print("[3/9] cleaning, weather join and features")
    data = io.load_all(paths, verbose=False)
    frames, season = _prepare(data, int(flags["install_lag_days"]), bool(flags.get("cumulative_gaps", True)))
    tr, va, te = frames["train"], frames["val"], frames["test"]
    if rehearse:
        hold = splits.consumer_folds(tr) == 0
        tr, va = tr[~hold], tr[hold]
        print(f"      rehearsal: validation split untouched; scoring {int(va[schema.ID].nunique())} held-back train homes")
    assert splits.leakage(tr, va) == 0 and splits.leakage(tr, te) == 0 and splits.leakage(va, te) == 0
    match = pd.concat(frames.values())["match_level"].value_counts(normalize=True).round(4).to_dict()
    tick("prepare", t)

    t = time.time()
    print("[4/9] training: install gate, Bayesian calibration (NUTS), boosting search, conformal bands")
    if adopt:
        from .challenger import SoilSenseV2  # imported here: it depends on this package's models
        model = SoilSenseV2(joblib.load(paths.artifacts / "model.joblib"), trials).fit(tr)
    else:
        model = SoilSenseModel(n_trials=trials).fit(tr)
    cv = model.cv_report
    print(f"      Bayesian checks passed: {cv['bayes'].get('passed')} | objective: {cv['objective']} "
          f"| CV WAPE (post-install): {cv['cv_wape_M3']:.3f}")
    tick("train", t)

    t = time.time()
    print("[5/9] " + ("rehearsal scoring (held-back train homes)" if rehearse
                      else f"sealed validation ({int(va[schema.ID].nunique())} untouched homes)"))
    sealed = splits.SealedValidation(paths)
    if not rehearse:
        sealed.check(force=force_val)
    pv = model.predict(va)
    truth = None
    if mode == "synthetic" and (paths.data_dir / "consumer_truth.parquet").exists():
        truth = pd.read_parquet(paths.data_dir / "consumer_truth.parquet")
    val_metrics = evaluate.evaluate(va, pv, truth=truth)
    stamp = ({"times_opened": 0} if rehearse else
             sealed.record(force=force_val, note="second model, adopted by the rule fixed on training homes" if adopt
                           else f"pipeline run, mode={mode}"))
    val_metrics["times_validation_opened"] = stamp["times_opened"]
    tick("validate", t)

    t = time.time()
    print("[6/9] test-split estimates (kept on this machine)")
    pt = model.predict(te)
    keep = te[[schema.ID, schema.POSTING]].join(pt[["p10", "p50", "p90", "consumption_hat", "self_use_hat", "post_gate"]])
    keep.to_parquet(paths.predictions / "test_ps5.parquet", index=False)
    test_block: dict = {"rows": int(len(keep)), "file": "predictions/<mode>/test_ps5.parquet (local only)"}
    truth_f = paths.data_dir / "test_truth.parquet"
    if mode == "synthetic" and truth_f.exists():
        truth = pd.read_parquet(truth_f)
        tt = te[[schema.ID, schema.POSTING]].copy()
        tt[schema.TARGET] = truth[schema.TARGET].to_numpy()
        test_block["synthetic_truth_wape_M3"] = round(wape(tt[schema.TARGET], pt["M3_full"]), 4)
    tick("test", t)

    t = time.time()
    print("[7/9] app artefacts (aggregates and public weather only)")
    last_month = int(pd.concat([va, te])[schema.POSTING].max().month)
    forecast = export_forecast(model, [tr, va, te], month=(last_month % 12) + 1)
    importance = model.feature_importance()
    metrics = {
        "meta": {"mode": mode, "config_version": cfg()["version"], "seed": cfg()["seed"], "versions": _versions(),
                 "generated_at": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(timespec="seconds"),
                 "timings_s": timings},
        "data": {"rows": audit_rep["rows"], "consumers": audit_rep["consumers"], "town_match_levels": match,
                 "flags": flags},
        "audit": {k: audit_rep[k] for k in audit_rep if k.startswith("H")},
        "physics_checks": {k: phys_checks[k] for k in ("L0", "L1", "L2")},
        "cv": cv,
        "validation": val_metrics,
        "test": test_block,
        "feature_importance": importance,
        "bayes": model.bayes.to_dict(),
        "export_forecast": forecast,
    }
    (paths.app / "summary.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    (paths.app / "bayes_params.json").write_text(json.dumps(model.bayes.to_dict(), indent=2), encoding="utf-8")
    (paths.app / "season_index.json").write_text(json.dumps({int(k): float(v) for k, v in season.items()}), encoding="utf-8")
    if mode == "synthetic":
        _demo_alerts([va, te], paths)
    joblib.dump(model, paths.artifacts / ("model_second.joblib" if adopt else "model.joblib"))
    tick("artefacts", t)

    t = time.time()
    print("[8/9] figures")
    figures.all_figures(val_metrics, importance, phys_checks, paths.figs, groups=cv.get("importance_by_group"))
    tick("figures", t)
    metrics["meta"]["timings_s"] = timings
    metrics["meta"]["total_s"] = round(time.time() - t0, 1)
    (paths.reports / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    (paths.app / "summary.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    print("[9/9] summary (held-out homes, post-install bills)")
    ab = val_metrics["ablation"]
    for m, v in ab.items():
        print(f"      {m:<22} WAPE {v['wape_post_install']:.3f}   MBE {v['mbe_pct_post_install']:+.3f}")
    iv = val_metrics["intervals_M4"]
    print(f"      P10-P90 coverage {iv['picp_p10_p90']:.3f} | install gate accuracy {val_metrics['install_gate_accuracy']:.3f}"
          f" | sizing agreement {val_metrics['sizing_agreement']['exact_agreement']}")
    bs = val_metrics["bootstrap"]
    print(f"      M3 WAPE 90% interval {bs['wape_ci90']['M3_full']} | M3 better than physics-only in "
          f"{bs['m3_better_than']['M1_physics']['share_of_resamples']:.0%} of resamples")
    hl, al = val_metrics["home_level"], val_metrics["alerts"]
    print(f"      homes within 10% over their post-install total: {hl['within_10pct_M3']} (thumb rule {hl['within_10pct_M0']})"
          f" | alerts: {al['homes_flagged']} of {al['homes_checked']} homes")
    if "against_injected_faults" in al:
        f = al["against_injected_faults"]
        for lvl in ("watch", "alert"):
            x = f[lvl]
            print(f"      {lvl} vs injected faults: precision {x['precision']} recall {x['recall']} "
                  f"median days to flag {x['median_days_to_flag']}")
    pr = val_metrics["pass_rule"]
    print(f"      PASS RULE: {'PASS' if pr['passed'] else 'FAIL'}  {pr}")
    print(f"done in {metrics['meta']['total_s']:.0f}s - metrics: {paths.reports / 'metrics.json'}")
    return metrics


def _demo_alerts(frames: list[pd.DataFrame], paths: RunPaths) -> None:
    """Alert list for the app demo, built from synthetic homes only (ids start with FAKE), with each home's
    history so the desk can see the drop. frames = [validation, test]; the twin's test answers are read here."""
    va, te = frames
    te = te.assign(**{schema.TARGET: pd.read_parquet(paths.data_dir / "test_truth.parquet")[schema.TARGET].to_numpy()})
    df = pd.concat([va, te])
    flags = alerts.flag_homes(df)
    ratios = alerts.bill_ratios(df)
    out = []
    for _, r in flags[flags["watch"]].iterrows():
        h = ratios[ratios[schema.ID] == r[schema.ID]]
        own = float(h["ratio"].iloc[0])
        out.append({"home": str(r[schema.ID]).replace("FAKE", "DEMO-"), "status": "Alert" if r["flagged"] else "Watch",
                    "division": r["division"], "kwp": round(r["kwp"], 1), "low_since": str(pd.Timestamp(r["watch_at"]).date()),
                    "drop": round(1 - float(h["ratio"].min()) / own, 3),
                    "history": [{"date": str(pd.Timestamp(t).date()), "made": round(float(g), 0), "expected": round(float(e) * own, 0)}
                                for t, g, e in zip(h[schema.POSTING], h[schema.TARGET], h["expected_kwh"])]})
    out.sort(key=lambda x: (x["status"] != "Alert", -x["drop"]))
    shared = PKG_ROOT / "artifacts" / "demo"
    shared.mkdir(parents=True, exist_ok=True)
    for folder in (paths.app, shared):
        (folder / "demo_alerts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="run on the synthetic twin")
    ap.add_argument("--force-val", action="store_true", help="re-open the sealed validation split (recorded)")
    ap.add_argument("--trials", type=int, default=None, help="Optuna trials (default from config)")
    ap.add_argument("--rehearse", action="store_true",
                    help="score held-back train homes instead of the validation split (no seal used)")
    ap.add_argument("--adopt", action="store_true",
                    help="score the second model, only if soilsense.challenger adopted it on training homes")
    a = ap.parse_args()
    run("synthetic" if a.synthetic else "real", force_val=a.force_val, trials=a.trials, rehearse=a.rehearse, adopt=a.adopt)


if __name__ == "__main__":
    cli()
