"""One answer for one home: the engine behind the calculator page (no Streamlit here, so it can be tested)."""
from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import numpy as np

from . import economics as eco
from . import geo, physics, soiling
from .config import PKG_ROOT, RunPaths, locations

SQFT_PER_KW = 100          # about 10 m2 of shade-free roof for each kW


def seed_demo() -> None:
    """On a fresh copy, put the shipped simulated results where the app looks for them. Never overwrites a real run."""
    demo, paths = PKG_ROOT / "demo", RunPaths("synthetic")
    if (paths.app / "summary.json").exists() or not (demo / "metrics.json").exists():
        return
    paths.ensure()
    for src, dst in (("metrics.json", paths.app / "summary.json"), ("metrics.json", paths.reports / "metrics.json"),
                     ("challenge.json", paths.reports / "challenge.json"), ("deep_checks.json", paths.reports / "deep_checks.json"),
                     ("physics_checks.json", paths.reports.parent / "physics_checks.json"),
                     ("demo_alerts.json", PKG_ROOT / "artifacts" / "demo" / "demo_alerts.json")):
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(demo / src, dst)


def app_mode() -> str:
    """Results on the challenge data when this machine has them, else the synthetic twin."""
    import os
    want = os.environ.get("SOILSENSE_APP_MODE")
    if want in ("real", "synthetic"):
        return want
    return "real" if (RunPaths("real").app / "summary.json").exists() else "synthetic"


def read_json(path: Path) -> dict | list | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def local_levels(bayes: dict | None) -> tuple[dict[str, float], float | None]:
    """Division levels learned from bills, averaged by town, and the middle level for towns without one."""
    mu = (bayes or {}).get("mu_div") or {}
    if not mu:
        return {}, None
    by_town: dict[str, list[float]] = {}
    for div, level in mu.items():
        by_town.setdefault(geo.match_town(div)[0], []).append(float(level))
    return {k: statistics.fmean(v) for k, v in by_town.items()}, statistics.median(float(x) for x in mu.values())


def advise(town: str, units: float, bayes: dict | None = None, roof_sqft: float | None = None,
           state_subsidy: bool = True) -> dict:
    """bayes=None gives the physics-only answer; otherwise output is scaled to what local meters show."""
    c = physics.monthly_climatology(town)
    levels, middle = local_levels(bayes)
    level = levels.get(town, middle) if middle else 1.0
    sigma = float((bayes or {}).get("sigma_k") or 0.12)
    p10, p50, p90 = (c[q].to_numpy() * level for q in ("p10", "p50", "p90"))
    use = np.full(12, float(units))
    best = eco.best_value_size(use, p50, state_subsidy=state_subsidy)
    rec = eco.best_value_size(use, p50, max_kw=roof_sqft / SQFT_PER_KW, state_subsidy=state_subsidy) if roof_sqft else best
    sizes = tuple(sorted({s for s in (rec - 1, rec, rec + 1) if s >= 1} | {1, 2, 3}))
    plan = eco.household_plan(use, p50, p10, p90, sigma_home=sigma, sizes=sizes, state_subsidy=state_subsidy)
    return {**plan, "town": town, "units": float(units), "level": level, "calibrated": bool(middle), "best_kw": best,
            "recommended_kw": rec, "roof_limits": rec < best, "fits_use_kw": eco.recommended_size(float(use.sum()), float(p50.sum())), "state_subsidy": state_subsidy,
            "rate": soiling.prior_rate(locations()["towns"][town]["soil_class"]), "p50_per_kw": p50.tolist()}


def cleaning(a: dict, month: int) -> dict:
    kw = max(a["recommended_kw"], 1)
    per_day = a["p50_per_kw"][month - 1] / eco.DAYS[month - 1]
    return eco.cleaning_advice(kw, per_day, a["units"], a["rate"], month, credited=a["sizes"][kw]["unpaid_kwh_p50"] < 1)


def demo_alerts() -> list:
    return read_json(PKG_ROOT / "artifacts" / "demo" / "demo_alerts.json") or []
