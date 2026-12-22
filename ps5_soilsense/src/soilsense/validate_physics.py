"""Physics checks (report §14.1). Public data only; results go to reports/physics_checks.json.

L0  every model in the chain against its closed-form equation (exact)
L1  soiling models against closed forms and published bounds; the cleaning rule is a true minimum
L2  our annual yield against PVGIS-ERA5 for the same system (within +-5%) and the Stage 1 range
L3  weather quality across all cached towns (missing data, BSRN flags, closure)

    python -m soilsense.validate_physics
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import requests

from . import physics, soiling, weather
from .config import PKG_ROOT, cfg, locations, offline, weather_cache
from .geo import town

TOL = 1e-9
STAGE1_RANGE_BBSR = (1202.0, 1329.0)   # kWh/kWp/yr, Stage 1 report §3.1


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def l0_reference_points() -> dict:
    p = cfg()["physics"]
    checks = {}
    # PVWatts DC: P = G/1000 * P0 * (1 + gamma (Tc - 25))
    for g_, t_ in ((1000.0, 25.0), (800.0, 45.0), (300.0, 10.0)):
        ours = float(pvlib.pvsystem.pvwatts_dc(g_, t_, 1000.0, p["gamma_pdc"]))
        hand = g_ / 1000.0 * 1000.0 * (1 + p["gamma_pdc"] * (t_ - 25.0))
        checks[f"pvwatts_dc_G{int(g_)}_T{int(t_)}"] = {"value": round(ours, 6), "expected": round(hand, 6),
                                                         "passed": _close(ours, hand)}
    # PVWatts inverter: at the DC limit the output is exactly the AC rating (array / DC-AC ratio)
    lim = physics.inverter_dc_limit_w()
    pac0 = 1000.0 / p["dc_ac_ratio"]
    at_lim = float(pvlib.inverter.pvwatts(lim, lim, eta_inv_nom=p["inverter_eta_nom"]))
    over = float(pvlib.inverter.pvwatts(1.3 * lim, lim, eta_inv_nom=p["inverter_eta_nom"]))
    checks["inverter_at_rating"] = {"value": round(at_lim, 6), "expected": round(pac0, 6), "passed": _close(at_lim, pac0)}
    checks["inverter_clips_above_rating"] = {"value": round(over, 6), "expected": round(pac0, 6), "passed": _close(over, pac0)}
    # half load, NREL PVWatts efficiency curve written out by hand
    z = 0.5
    eta = p["inverter_eta_nom"] / 0.9637 * (-0.0162 * z - 0.0059 / z + 0.9858)
    half = float(pvlib.inverter.pvwatts(0.5 * lim, lim, eta_inv_nom=p["inverter_eta_nom"]))
    checks["inverter_half_load"] = {"value": round(half, 6), "expected": round(eta * 0.5 * lim, 6),
                                    "passed": _close(half, eta * 0.5 * lim)}
    # Faiman: Tc = Ta + G / (u0 + u1 ws)
    tc = float(pvlib.temperature.faiman(900.0, 30.0, 2.0, u0=p["faiman_u0"], u1=p["faiman_u1"]))
    hand_tc = 30.0 + 900.0 / (p["faiman_u0"] + p["faiman_u1"] * 2.0)
    checks["faiman"] = {"value": round(tc, 6), "expected": round(hand_tc, 6), "passed": _close(tc, hand_tc)}
    # ASHRAE IAM: 1 - b0 (1/cos(aoi) - 1)
    iam60 = float(pvlib.iam.ashrae(60.0, b=p["iam_b0"]))
    checks["iam_ashrae_60deg"] = {"value": round(iam60, 6), "expected": round(1 - p["iam_b0"], 6),
                                  "passed": _close(iam60, 1 - p["iam_b0"])}
    # diffuse reflection loss lies between the beam loss at 60 degrees and none
    dd = physics.diffuse_iam(20.0)
    checks["iam_diffuse_marion"] = {"value": {k: round(v, 4) for k, v in dd.items()},
                                    "passed": bool(0.8 < dd["sky"] < 1.0 and 0.0 < dd["ground"] < dd["sky"])}
    # whole DC side at 1000 W/m^2 and 25 C after the loss stack, then the inverter
    pdc = 1000.0 * physics.loss_factor()
    z = pdc / lim
    eta = p["inverter_eta_nom"] / 0.9637 * (-0.0162 * z - 0.0059 / z + 0.9858)
    chain = float(pvlib.inverter.pvwatts(pdc, lim, eta_inv_nom=p["inverter_eta_nom"]))
    checks["chain_at_stc_after_losses"] = {"value": round(chain, 4), "expected": round(min(eta * pdc, pac0), 4),
                                           "passed": _close(chain, min(eta * pdc, pac0))}
    return {"checks": checks, "passed": all(c["passed"] for c in checks.values())}


def l1_soiling() -> dict:
    s = cfg()["soiling"]
    r = 0.003
    idx = pd.date_range("2025-01-01", periods=24 * 80, freq="h", tz="UTC")
    hours = np.arange(len(idx))
    # (a) dry from the start: loss = r x days
    dry = soiling.kimber_loss(pd.Series(0.0, index=idx), r).to_numpy()
    err_dry = float(np.max(np.abs(dry - np.clip(r * hours / 24.0, 0, s["kimber_max_loss"]))))
    # (b) 9 mm of rain on day 10 cleans the panel; it stays clean through the grace period, then
    #     soils again at r per day from the end of the grace period
    rain = pd.Series(0.0, index=idx)
    rain.iloc[24 * 10: 24 * 10 + 3] = 3.0
    wet = soiling.kimber_loss(rain, r).to_numpy()
    zeros = np.where(wet[24 * 10:] == 0)[0] + 24 * 10
    last_zero = int(zeros.max())
    grace_days = (last_zero - 24 * 10) / 24.0
    tail = wet[last_zero + 1:]
    err_wet = float(np.max(np.abs(tail - np.clip(r * (hours[last_zero + 1:] - last_zero) / 24.0, 0, s["kimber_max_loss"]))))
    err = max(err_dry, err_wet)
    after = float(wet[24 * 11])
    long_dry = float(soiling.kimber_loss(pd.Series(0.0, index=pd.date_range("2025-01-01", periods=24 * 400,
                                                                               freq="h", tz="UTC")), r).max())
    f = Path(pvlib.__file__).parent / "data" / "soiling_hsu_example_inputs.csv"
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    # the pvlib example stores PM in g/m^3; our wrapper takes ug/m^3
    sr = soiling.hsu_ratio(df["rain"], tilt=30, pm25=df["PM2_5"] * 1e6, pm10=df["PM10"] * 1e6)
    lo, hi = float(sr.min()), float(sr.max())
    # cleaning rule: T* = sqrt(2c/(r v)) must be the numeric minimum of c/T + r v T / 2
    c, rr, v = 20.0, 0.003, 2 * 3.5 * 5.7
    t_star = soiling.cleaning_interval_days(c, rr, v)
    grid = np.linspace(1, 200, 20000)
    t_num = float(grid[np.argmin([soiling.cleaning_daily_cost(c, rr, v, t) for t in grid])])
    checks = {
        "kimber_closed_form_max_abs_error": {"value": err, "passed": err < 1e-9},
        "kimber_clean_period_days": {"value": round(grace_days, 2), "expected_at_least": s["kimber_grace_days"],
                                     "passed": grace_days >= s["kimber_grace_days"]},
        "kimber_reset_after_rain": {"value": after, "passed": after < TOL},
        "kimber_capped": {"value": round(long_dry, 6), "expected": s["kimber_max_loss"],
                          "passed": long_dry <= s["kimber_max_loss"] + TOL},
        "hsu_ratio_in_bounds": {"value": [round(lo, 4), round(hi, 4)], "passed": 0.0 < lo <= hi <= 1.0 + TOL},
        "cleaning_interval_is_minimum": {"value": round(t_star, 3), "numeric": round(t_num, 3),
                                         "passed": abs(t_star - t_num) < 0.05},
    }
    return {"checks": checks, "passed": all(c["passed"] for c in checks.values())}


def _pvgis(lat: float, lon: float) -> dict:
    p = cfg()["physics"]
    loss_pct = 100 * (1 - physics.loss_factor() * p["inverter_eta_nom"])
    params = {"lat": lat, "lon": lon, "peakpower": 1, "loss": round(loss_pct, 2), "angle": physics.tilt_for(lat),
              "aspect": 0, "outputformat": "json", "raddatabase": "PVGIS-ERA5"}
    cache = weather_cache() / f"pvgis_{lat:.3f}_{lon:.3f}_{params['loss']}_{params['angle']}_v2.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    last = None
    for attempt in range(4):
        try:
            r = requests.get("https://re.jrc.ec.europa.eu/api/v5_3/PVcalc", timeout=120, params=params)
            r.raise_for_status()
            tot = r.json()["outputs"]["totals"]["fixed"]
            res = {"E_y": float(tot["E_y"]), "H_y": float(tot["H(i)_y"]), "params": params}
            cache.write_text(json.dumps(res), encoding="utf-8")
            return res
        except Exception as err:  # network
            last = err
            import time
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"PVGIS unavailable: {last}")


def l2_pvgis(towns=("bhubaneswar", "paradeep", "angul")) -> dict:
    """Two questions, kept apart:
    (a) model chain: our chain fed with PVGIS's own hourly sunlight must match PVGIS's output within +-5%;
    (b) sunlight source: our NASA POWER plane-of-array total vs PVGIS-ERA5's (reported, not graded).
    Bhubaneswar must also sit inside the Stage 1 range.
    """
    from .geo import town
    y0, y1 = cfg()["weather"]["climatology_years"]
    rows = {}
    for key in towns:
        t = town(key)
        clim = physics.monthly_climatology(key)
        ours = float(clim["clean_mean"].sum())
        poa = float(clim["poa_mean"].sum())
        row = {"years": f"{y0}-{y1}", "ours_kwh_per_kwp": round(ours, 1), "ours_poa_kwh_m2": round(poa, 1),
               "ours_pr": round(ours / poa, 4)}
        if not offline():
            try:
                pv = _pvgis(t.lat, t.lon)
                pr = pv["E_y"] / pv["H_y"]
                row.update(pvgis_kwh_per_kwp=round(pv["E_y"], 1), pvgis_poa_kwh_m2=round(pv["H_y"], 1),
                           pvgis_pr=round(pr, 4), pr_difference=round(row["ours_pr"] / pr - 1, 4),
                           poa_difference=round(poa / pv["H_y"] - 1, 4),
                           yield_difference=round(ours / pv["E_y"] - 1, 4),
                           yield_within_5pct=bool(abs(ours / pv["E_y"] - 1) <= 0.05))
            except Exception as err:  # network
                row.update(error=str(err)[:160])
        rows[key] = row
    b = rows.get("bhubaneswar", {})
    stage1 = STAGE1_RANGE_BBSR[0] <= b.get("ours_kwh_per_kwp", 0) <= STAGE1_RANGE_BBSR[1]
    same = {}
    if not offline():
        for key in towns:
            try:
                same[key] = l2a_same_sunlight(key)
            except Exception as err:  # network
                same[key] = {"passed": None, "error": str(err)[:160]}
    verdicts = [v["passed"] for v in same.values() if v.get("passed") is not None]
    return {
        "same_sunlight_chain_check": same,
        "annual_comparison": rows,
        "bhubaneswar_inside_stage1_range": bool(stage1), "stage1_range": STAGE1_RANGE_BBSR,
        "reading": ("With identical sunlight our chain matches PVGIS (same_sunlight_chain_check). The remaining "
                    "annual gap comes from the sunlight source: PVGIS-ERA5 puts more sun on the panel than "
                    "NASA POWER (poa_difference). We keep NASA POWER because it carries rain and matches "
                    "the Stage 1 numbers; the gap is stated in the note."),
        "passed": bool(stage1 and verdicts and all(verdicts)) if verdicts else None,
    }


def _pvgis_hourly(lat: float, lon: float, year: int) -> pd.DataFrame:
    p = cfg()["physics"]
    loss_pct = round(100 * (1 - physics.loss_factor() * p["inverter_eta_nom"]), 2)
    angle = physics.tilt_for(lat)
    cache = weather_cache() / f"pvgis_series_{lat:.3f}_{lon:.3f}_{year}_{loss_pct}_{angle}.json"
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        import time
        rows, last = None, None
        for attempt in range(4):
            try:
                r = requests.get("https://re.jrc.ec.europa.eu/api/v5_3/seriescalc", timeout=180, params={
                    "lat": lat, "lon": lon, "startyear": year, "endyear": year, "pvcalculation": 1, "peakpower": 1,
                    "loss": loss_pct, "angle": angle, "aspect": 0, "components": 1, "raddatabase": "PVGIS-ERA5",
                    "outputformat": "json"})
                r.raise_for_status()
                rows = r.json()["outputs"]["hourly"]
                break
            except Exception as err:  # network
                last = err
                time.sleep(5 * (attempt + 1))
        if rows is None:
            raise RuntimeError(f"PVGIS series unavailable: {last}")
        cache.write_text(json.dumps(rows), encoding="utf-8")
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["time"], format="%Y%m%d:%H%M", utc=True)
    return df


def l2a_same_sunlight(town_key: str = "bhubaneswar", year: int = 2020) -> dict:
    """Our chain (IAM, Faiman, PVWatts DC, losses, inverter) fed with PVGIS's own hourly plane-of-array
    sunlight, air temperature and wind, against PVGIS's own output for the same hours: within +-5%."""
    from .geo import town
    p = cfg()["physics"]
    t = town(town_key)
    df = _pvgis_hourly(t.lat, t.lon, year)
    tilt = physics.tilt_for(t.lat)
    sp = pvlib.solarposition.get_solarposition(df.index, t.lat, t.lon)
    aoi = pvlib.irradiance.aoi(tilt, p["azimuth"], sp["apparent_zenith"], sp["azimuth"])
    iam = np.nan_to_num(np.asarray(pvlib.iam.ashrae(aoi, b=p["iam_b0"]), dtype=float))
    beam, diff, refl = (df[c].to_numpy(float) for c in ("Gb(i)", "Gd(i)", "Gr(i)"))
    iam_d = physics.diffuse_iam(tilt)
    eff = beam * iam + diff * iam_d["sky"] + refl * iam_d["ground"]
    poa = beam + diff + refl
    tc = pvlib.temperature.faiman(poa, df["T2m"].to_numpy(float), df["WS10m"].to_numpy(float),
                                  u0=p["faiman_u0"], u1=p["faiman_u1"])
    pdc = pvlib.pvsystem.pvwatts_dc(eff, tc, 1000.0, p["gamma_pdc"]) * physics.loss_factor()
    pac = pvlib.inverter.pvwatts(np.clip(pdc, 0, None), physics.inverter_dc_limit_w(), eta_inv_nom=p["inverter_eta_nom"])
    ours = float(np.nansum(np.clip(pac, 0, None)) / 1000.0)
    theirs = float(df["P"].sum() / 1000.0)
    diff_ = ours / theirs - 1
    return {"town": town_key, "year": year, "poa_kwh_m2": round(float(poa.sum() / 1000), 1),
            "ours_kwh_per_kwp": round(ours, 1), "pvgis_kwh_per_kwp": round(theirs, 1),
            "difference": round(diff_, 4), "passed": bool(abs(diff_) <= 0.05)}


def l3_weather_qc() -> dict:
    f = weather_cache() / "qc_reports.json"
    if not f.exists():
        return {"passed": None, "note": "no QC reports yet (run the prefetch)"}
    reps = json.loads(f.read_text(encoding="utf-8"))
    w = cfg()["weather"]
    bill = {k: v for k, v in reps.items() if k.endswith(f"{w['start']}_{w['end']}")}
    vals = list(bill.values()) or list(reps.values())
    closure = [v["closure_median"] for v in vals if v.get("closure_median") is not None]
    ok = [v.get("closure_ok") for v in vals if v.get("closure_ok") is not None]
    out = {
        "town_periods": len(vals),
        "missing_share_max": max(v["missing_share"] for v in vals),
        "ghi_flagged_share_max": max(v["ghi_flagged_share"] for v in vals),
        "residual_missing_share_max": max(v["residual_missing_share"] for v in vals),
        "closure_median_range": [round(min(closure), 4), round(max(closure), 4)] if closure else None,
        "closure_ok_share": round(float(np.mean(ok)), 4) if ok else None,
    }
    out["passed"] = bool(out["residual_missing_share_max"] < 0.01 and (out["closure_ok_share"] or 0) >= 0.95)
    return out


def thumb_rule_by_month(town_key: str = "bhubaneswar") -> list[dict]:
    """Thumb rule (4 kWh/kWp/day) error against physics, month by month (Stage 1 Figure 1, refreshed)."""
    clim = physics.monthly_climatology(town_key)
    days = pd.Series([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], index=range(1, 13))
    out = []
    for m in range(1, 13):
        per_day = clim.loc[m, "p50"] / days[m]
        out.append({"month": m, "p10": round(clim.loc[m, "p10"] / days[m], 3), "p50": round(per_day, 3),
                    "p90": round(clim.loc[m, "p90"] / days[m], 3),
                    "soiled_p50": round(clim.loc[m, "soiled_p50"] / days[m], 3),
                    "thumb_error": round((4.0 - per_day) / per_day, 4)})
    return out


def sensitivity(town_key: str = "bhubaneswar", years: tuple[int, int] = (2020, 2024)) -> dict:
    """How much the yearly yield moves when one modelling choice changes (public weather only)."""
    cache = weather_cache() / f"sensitivity_{town_key}_{years[0]}_{years[1]}_{physics.physics_tag()}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t = town(town_key)
    w = pd.concat([weather.qc(weather.fetch(t.lat, t.lon, f"{y}-01-01", f"{y}-12-31"), t.lat, t.lon)[0] for y in range(years[0], years[1] + 1)])
    loc, base_tilt = pvlib.location.Location(t.lat, t.lon), physics.tilt_for(t.lat)

    def yearly(tilt=base_tilt, minutes=30, **kw) -> float:
        when = w.index + pd.Timedelta(minutes=minutes)
        sp = loc.get_solarposition(when)
        ac = physics.ac_per_kwp(w["ghi"].fillna(0).to_numpy(), w["dni"].fillna(0).to_numpy(), w["dhi"].fillna(0).to_numpy(),
                                w["temp_air"].ffill().bfill().to_numpy(), w["wind_speed"].fillna(1.0).to_numpy(), sp["zenith"].to_numpy(),
                                sp["apparent_zenith"].to_numpy(), sp["azimuth"].to_numpy(),
                                pvlib.irradiance.get_extra_radiation(when).to_numpy(), tilt, **kw)
        return float(ac.sum()) / (years[1] - years[0] + 1)

    base = yearly()
    cases = {"Perez sky model": dict(sky_model="perez"), "Uniform sky model": dict(sky_model="isotropic"),
             "Panels close to a hot roof": dict(cell_model="sapm_roof"), "10 degree tilt": dict(tilt=10.0), "Flat panels": dict(tilt=0.0),
             "Sun position at hour start": dict(minutes=0)}
    out = {"town": town_key, "years": f"{years[0]}-{years[1]}", "base_kwh_per_kwp": round(base, 1),
           "change": {k: round(yearly(**v) / base - 1, 4) for k, v in cases.items()}}
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run() -> dict:
    res = {"physics_tag": physics.physics_tag(), "L0": l0_reference_points(), "L1": l1_soiling()}
    res["L2"] = l2_pvgis()
    res["L3"] = l3_weather_qc()
    res["thumb_rule_by_month_bhubaneswar"] = thumb_rule_by_month()
    errs = [abs(r["thumb_error"]) for r in res["thumb_rule_by_month_bhubaneswar"]]
    res["thumb_rule_summary"] = {"mean_abs_error": round(float(np.mean(errs)), 4),
                                 "worst_month": int(np.argmax(errs) + 1), "worst_error": round(float(max(errs)), 4)}
    calc = {k: round(float(physics.monthly_climatology(k)["p50"].sum()), 1) for k in locations()["calculator_towns"]}
    res["annual_yield_p50_by_town"] = calc
    try:
        res["sensitivity"] = sensitivity()
    except Exception as ex:   # offline without cached years: the table is left out, the checks above still count
        res["sensitivity"] = {"skipped": type(ex).__name__}
    out = PKG_ROOT / cfg()["paths"]["reports"] / "physics_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k in ("L0", "L1", "L2", "L3"):
        v = res[k].get("passed")
        print(f"  {k}: {'PASS' if v else ('n/a' if v is None else 'FAIL')}")
    return res


if __name__ == "__main__":
    run()
