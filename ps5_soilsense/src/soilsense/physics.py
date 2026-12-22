"""Physics core (S3-S4): hourly weather -> AC energy per kWp, clean, soiled and clear-sky.

Model chain (report §6): mid-hour solar position, Hay-Davies transposition, ASHRAE IAM,
Faiman cell temperature, PVWatts DC with a 12.3% loss stack (soiling excluded), PVWatts inverter.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pvlib

from . import soiling, weather
from .config import PKG_ROOT, cfg, offline, read_parquet_cache, weather_cache, write_parquet_atomic
from .geo import Town, town

# Report §3.1: Bhubaneswar clean-panel kWh/kWp/day (2019-2024, NASA POWER) used only when offline.
FALLBACK_BBSR = {
    1: (3.01, 3.34, 3.51), 2: (3.53, 4.18, 4.38), 3: (3.70, 4.09, 4.32), 4: (3.94, 4.20, 4.35),
    5: (3.93, 4.06, 4.20), 6: (3.00, 3.32, 3.45), 7: (2.52, 2.88, 3.21), 8: (2.55, 2.74, 3.02),
    9: (2.91, 3.11, 3.52), 10: (3.50, 3.66, 3.79), 11: (3.35, 3.56, 3.89), 12: (2.93, 3.21, 3.62),
}
CLEARSKY_OVER_CLEAN = 1.45  # offline upper bound multiplier on the monthly P90


def tilt_for(lat: float) -> float:
    t = cfg()["physics"]["tilt"]
    return float(round(lat)) if t == "latitude" else float(t)


def loss_factor() -> float:
    return 1.0 - cfg()["physics"]["losses_pct"] / 100.0


def inverter_dc_limit_w(pdc0_array_w: float = 1000.0) -> float:
    """PVWatts inverter DC input limit for a DC/AC ratio: AC rating = array / ratio = eta_nom x DC limit."""
    p = cfg()["physics"]
    return pdc0_array_w / p["dc_ac_ratio"] / p["inverter_eta_nom"]


@lru_cache(maxsize=32)
def diffuse_iam(tilt: float) -> dict[str, float]:
    """ASHRAE reflection loss integrated over the sky and ground domes (Marion 2017), so that diffuse
    light also loses what the glass reflects, not only the direct beam."""
    d = pvlib.iam.marion_diffuse("ashrae", float(tilt), b=cfg()["physics"]["iam_b0"])
    return {k: float(np.asarray(v)) for k, v in d.items()}


def physics_tag() -> str:
    """Short hash of every setting that changes the energy numbers; part of each cache file name."""
    c = cfg()
    blob = json.dumps({"physics": c["physics"], "soiling": {k: v for k, v in c["soiling"].items()
                                                            if k.startswith("kimber") or k == "rate_by_class"},
                       "qc": [c["weather"]["max_gap_hours"]], "v": 4}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def ac_per_kwp(ghi, dni, dhi, temp_air, wind, zenith, app_zenith, azimuth, dni_extra, tilt: float,
               return_poa: bool = False, sky_model: str = "haydavies", cell_model: str = "faiman"):
    """AC energy in kWh per kWp for each hour (inputs are hourly means, W/m^2); optionally plane-of-array kWh/m^2."""
    p = cfg()["physics"]
    airmass = pvlib.atmosphere.get_relative_airmass(app_zenith)
    poa = pvlib.irradiance.get_total_irradiance(
        tilt, p["azimuth"], app_zenith, azimuth, dni, ghi, dhi,
        dni_extra=dni_extra, airmass=airmass, albedo=p["albedo"], model=sky_model,
    )
    aoi = pvlib.irradiance.aoi(tilt, p["azimuth"], app_zenith, azimuth)
    iam = pvlib.iam.ashrae(aoi, b=p["iam_b0"])
    iam_d = diffuse_iam(tilt)
    beam = np.nan_to_num(np.asarray(poa["poa_direct"], dtype=float))
    sky = np.nan_to_num(np.asarray(poa["poa_sky_diffuse"], dtype=float))
    ground = np.nan_to_num(np.asarray(poa["poa_ground_diffuse"], dtype=float))
    eff = np.clip(beam * np.nan_to_num(np.asarray(iam, dtype=float)) + sky * iam_d["sky"] + ground * iam_d["ground"], 0, None)
    poa_global = np.nan_to_num(np.asarray(poa["poa_global"], dtype=float)).clip(min=0)
    ta, ws = np.asarray(temp_air, dtype=float), np.asarray(wind, dtype=float)
    if cell_model == "sapm_roof":      # glass modules mounted close to a roof (King et al. 2004)
        tcell = pvlib.temperature.sapm_cell(poa_global, ta, ws, a=-2.98, b=-0.0471, deltaT=1)
    else:
        tcell = pvlib.temperature.faiman(poa_global, ta, ws, u0=p["faiman_u0"], u1=p["faiman_u1"])
    pdc0 = 1000.0
    pdc = pvlib.pvsystem.pvwatts_dc(eff, tcell, pdc0, p["gamma_pdc"]) * loss_factor()
    pac = pvlib.inverter.pvwatts(np.clip(pdc, 0, None), inverter_dc_limit_w(pdc0), eta_inv_nom=p["inverter_eta_nom"])
    ac = np.clip(np.nan_to_num(np.asarray(pac, dtype=float)), 0, None) / 1000.0
    return (ac, poa_global / 1000.0) if return_poa else ac


def hourly_energy(t: Town, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Hourly clean AC, clear-sky AC and soiling loss per kWp for one town."""
    w = weather.fetch(t.lat, t.lon, start, end)
    w, qc_report = weather.qc(w, t.lat, t.lon)
    mid = w.index + pd.Timedelta(minutes=30)
    loc = pvlib.location.Location(t.lat, t.lon)
    sp = loc.get_solarposition(mid)
    sp.index = w.index
    dni_extra = pvlib.irradiance.get_extra_radiation(mid).to_numpy()
    tilt = tilt_for(t.lat)
    args = (sp["zenith"].to_numpy(), sp["apparent_zenith"].to_numpy(), sp["azimuth"].to_numpy(), dni_extra, tilt)
    clean, poa = ac_per_kwp(w["ghi"].fillna(0).to_numpy(), w["dni"].fillna(0).to_numpy(), w["dhi"].fillna(0).to_numpy(),
                            w["temp_air"].ffill().bfill().to_numpy(), w["wind_speed"].fillna(1.0).to_numpy(), *args,
                            return_poa=True)
    cs = loc.get_clearsky(mid, model="ineichen", solar_position=sp.set_index(mid))
    cs.index = w.index
    clear = ac_per_kwp(cs["ghi"].to_numpy(), cs["dni"].to_numpy(), cs["dhi"].to_numpy(),
                       w["temp_air"].ffill().bfill().to_numpy(), w["wind_speed"].fillna(1.0).to_numpy(), *args)
    loss = soiling.kimber_loss(w["precip_mm"], soiling.prior_rate(t.soil_class))
    out = pd.DataFrame({
        "ac_clean": clean,
        "poa": poa,
        "ac_clear": np.maximum(clear, clean),
        "soil_loss": loss.to_numpy(),
        "rain_mm": w["precip_mm"].to_numpy(),
        "temp_air": w["temp_air"].to_numpy(),
    }, index=w.index)
    out["ac_soiled"] = out["ac_clean"] * (1 - out["soil_loss"])
    return out, qc_report


def _fallback_daily(t: Town, start: str, end: str) -> pd.DataFrame:
    days = pd.date_range(start, end, freq="D")
    p50 = np.array([FALLBACK_BBSR[d.month][1] for d in days])
    p90 = np.array([FALLBACK_BBSR[d.month][2] for d in days])
    dry = np.array([d.month in (11, 12, 1, 2, 3, 4) for d in days])
    loss = np.where(dry, 0.05, 0.0)
    return pd.DataFrame({
        "ac_clean": p50, "poa": p50 / 0.80, "ac_clear": p90 * CLEARSKY_OVER_CLEAN, "ac_soiled": p50 * (1 - loss),
        "soil_loss": loss, "rain_mm": np.where(dry, 0.5, 8.0), "temp_air": 28.0,
    }, index=days.rename("date"))


@lru_cache(maxsize=64)
def town_daily(town_key: str, start: str, end: str) -> pd.DataFrame:
    """Daily kWh/kWp (local date, IST) for a town, cached to disk. Falls back to report climatology offline."""
    f = weather_cache() / f"daily_{town_key}_{start}_{end}_{physics_tag()}.parquet"
    cached = read_parquet_cache(f)
    if cached is not None:
        return cached
    t = town(town_key)
    try:
        hourly, qc_report = hourly_energy(t, start, end)
    except RuntimeError:
        if not offline():
            raise
        return _fallback_daily(t, start, end)
    local = hourly.tz_convert("Asia/Kolkata")
    daily = local.resample("D").agg({
        "ac_clean": "sum", "poa": "sum", "ac_clear": "sum", "ac_soiled": "sum", "soil_loss": "mean",
        "rain_mm": "sum", "temp_air": "mean",
    })
    daily.index = daily.index.tz_localize(None).rename("date")
    daily = daily.loc[start:end]
    write_parquet_atomic(daily, f)
    qc_file = weather_cache() / "qc_reports.json"
    reports = json.loads(qc_file.read_text(encoding="utf-8")) if qc_file.exists() else {}
    reports[f"{town_key}_{start}_{end}"] = qc_report
    qc_file.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return daily


def window_sums(daily: pd.DataFrame, starts: pd.Series, ends: pd.Series, cols: list[str]) -> pd.DataFrame:
    """Sum daily columns over [start, end) windows using cumulative sums (fast for thousands of bills)."""
    idx = daily.index
    cum = daily[cols].cumsum()
    cum0 = pd.concat([pd.DataFrame(0.0, index=[idx[0] - pd.Timedelta(days=1)], columns=cols), cum])

    def at(dates: pd.Series) -> np.ndarray:
        d = pd.to_datetime(dates).dt.normalize()
        d = d.clip(lower=cum0.index[0], upper=cum0.index[-1])
        pos = cum0.index.searchsorted(d, side="right") - 1
        return cum0.to_numpy()[np.clip(pos, 0, len(cum0) - 1)]

    vals = at(ends - pd.Timedelta(days=1)) - at(starts - pd.Timedelta(days=1))
    return pd.DataFrame(vals, columns=cols, index=starts.index)


@lru_cache(maxsize=1)
def _shipped_climatology() -> dict:
    """Monthly output per kW for the calculator towns, worked out by this module from public weather."""
    f = PKG_ROOT / "demo" / "climatology.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def monthly_climatology(town_key: str, years: tuple[int, int] | None = None) -> pd.DataFrame:
    """Monthly kWh/kWp P10/P50/P90 across weather years (for the household calculator)."""
    y0, y1 = years or tuple(cfg()["weather"]["climatology_years"])
    f = weather_cache() / f"clim_{town_key}_{y0}_{y1}_{physics_tag()}.parquet"
    cached = read_parquet_cache(f)
    if cached is not None:
        return cached
    shipped = _shipped_climatology().get(f"{town_key}_{y0}_{y1}_{physics_tag()}")
    if shipped:                              # so the app opens at once, without downloading 15 years of weather
        return pd.DataFrame(shipped, index=pd.RangeIndex(1, 13, name="month"))
    try:
        d = town_daily(town_key, f"{y0}-01-01", f"{y1}-12-31")
        m = d.resample("MS").agg({"ac_clean": "sum", "ac_soiled": "sum", "rain_mm": "sum", "poa": "sum"})
        m["year"], m["month"] = m.index.year, m.index.month
        g = m.groupby("month")
        out = pd.DataFrame({
            "p10": g["ac_clean"].quantile(0.1), "p50": g["ac_clean"].quantile(0.5), "p90": g["ac_clean"].quantile(0.9),
            "soiled_p50": g["ac_soiled"].quantile(0.5), "rain_mm": g["rain_mm"].mean(),
            "poa_mean": g["poa"].mean(), "clean_mean": g["ac_clean"].mean(),
        })
    except RuntimeError:
        if not offline():
            raise
        days_in = pd.Series([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], index=range(1, 13))
        out = pd.DataFrame({k: [FALLBACK_BBSR[m][i] * days_in[m] for m in range(1, 13)]
                            for i, k in enumerate(["p10", "p50", "p90"])}, index=range(1, 13))
        out["soiled_p50"] = out["p50"] * 0.96
        out["poa_mean"] = out["p50"] / 0.80
        out["clean_mean"] = out["p50"]
        out["rain_mm"] = [10, 15, 25, 30, 70, 230, 330, 330, 260, 150, 30, 8]
        out.index.name = "month"
        return out
    write_parquet_atomic(out, f)
    return out
