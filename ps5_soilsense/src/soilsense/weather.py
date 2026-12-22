"""NASA POWER hourly weather: fetch, cache and quality control (S1-S2).

Only public weather for town coordinates is requested; no challenge data leaves the machine.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import requests

from .config import cfg, offline, read_parquet_cache, weather_cache, write_parquet_atomic

API = "https://power.larc.nasa.gov/api/temporal/hourly/point"
RENAME = {
    "ALLSKY_SFC_SW_DWN": "ghi",
    "ALLSKY_SFC_SW_DNI": "dni",
    "ALLSKY_SFC_SW_DIFF": "dhi",
    "T2M": "temp_air",
    "WS10M": "wind_speed",
    "PRECTOTCORR": "precip_mm",
}


def _cache_file(lat: float, lon: float, year: int) -> Path:
    return weather_cache() / f"power_{lat:.3f}_{lon:.3f}_{year}.parquet"


def _request(lat: float, lon: float, start: str, end: str, retries: int = 4) -> pd.DataFrame:
    params = {
        "parameters": ",".join(cfg()["weather"]["parameters"]),
        "community": "RE",
        "longitude": f"{lon:.3f}",
        "latitude": f"{lat:.3f}",
        "start": start,
        "end": end,
        "format": "JSON",
        "time-standard": "UTC",
    }
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(API, params=params, timeout=180)
            r.raise_for_status()
            block = r.json()["properties"]["parameter"]
            df = pd.DataFrame(block)
            df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
            return df.rename(columns=RENAME).sort_index()
        except Exception as err:  # network hiccups and rate limits
            last_err = err
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"NASA POWER request failed for {lat},{lon} {start}-{end}: {last_err}")


def fetch_year(lat: float, lon: float, year: int) -> pd.DataFrame:
    f = _cache_file(lat, lon, year)
    cached = read_parquet_cache(f)
    if cached is not None:
        return cached
    if offline():
        raise RuntimeError("offline mode and no cached weather for this location/year")
    df = _request(lat, lon, f"{year}0101", f"{year}1231")
    write_parquet_atomic(df, f)
    return df


def fetch(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Hourly weather between two dates (inclusive), UTC index, cached per calendar year."""
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
    parts = [fetch_year(lat, lon, y) for y in range(s.year, e.year + 1)]
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    return df.loc[s:e]


def qc(df: pd.DataFrame, lat: float, lon: float) -> tuple[pd.DataFrame, dict]:
    """Report §5.2 checks: missing codes, night zeroing, BSRN-style limits, closure, short gap fill."""
    out = df.copy().replace(-999.0, np.nan)
    n = len(out)
    missing_share = float(out[["ghi", "dni", "dhi", "temp_air"]].isna().any(axis=1).mean()) if n else 0.0
    mid = out.index + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(mid, lat, lon)
    sp.index = out.index
    night = sp["apparent_elevation"].to_numpy() <= 0
    for c in ("ghi", "dni", "dhi"):
        out.loc[night, c] = 0.0
    e0 = pvlib.irradiance.get_extra_radiation(mid).to_numpy()
    cosz = np.cos(np.radians(sp["zenith"].to_numpy())).clip(min=0)
    ghi_max = 1.5 * e0 * cosz**1.2 + 100
    bad_ghi = out["ghi"].to_numpy() > ghi_max
    bad_dni = out["dni"].to_numpy() > e0
    out.loc[bad_ghi, "ghi"] = np.nan
    out.loc[bad_dni, "dni"] = np.nan
    day = (~night) & (out["ghi"].to_numpy() > 50)
    closure = ((out["dni"] * cosz + out["dhi"]) / out["ghi"]).to_numpy()[day]
    closure = closure[np.isfinite(closure)]
    gap = int(cfg()["weather"]["max_gap_hours"])
    out = out.interpolate(method="time", limit=gap, limit_area="inside")
    # longer gaps: the same hour of day in the same month (never zero, which would bias energy down)
    irr = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]
    still = out[irr].isna().any(axis=1)
    long_gap_share = float(still[~night].mean()) if n else 0.0
    if still.any():
        typical = out[irr].groupby([out.index.month, out.index.hour]).transform("median")
        out[irr] = out[irr].fillna(typical)
        hourly = out[irr].groupby(out.index.hour).transform("median")   # whole month missing
        out[irr] = out[irr].fillna(hourly)
    day_missing = out.loc[~night, ["ghi", "dni", "dhi"]].isna().any(axis=1)
    if day_missing.any():
        raise ValueError(f"weather unusable at {lat:.3f},{lon:.3f}: {int(day_missing.sum())} daytime hours have "
                         "no sunlight value even after filling; refetch or use the offline climatology")
    for c in ("ghi", "dni", "dhi"):
        out.loc[night, c] = 0.0
    out["precip_mm"] = out["precip_mm"].fillna(0.0)
    lo, hi = cfg()["weather"]["closure_band"]
    closure_med = float(np.median(closure)) if closure.size else float("nan")
    report = {
        "hours": int(n),
        "missing_share": round(missing_share, 5),
        "ghi_flagged_share": round(float(bad_ghi.mean()) if n else 0.0, 5),
        "dni_flagged_share": round(float(bad_dni.mean()) if n else 0.0, 5),
        "closure_median": round(closure_med, 4) if closure.size else None,
        "closure_ok": bool(lo <= closure_med <= hi) if closure.size else None,
        "long_gap_daytime_share_filled": round(long_gap_share, 5),
        "residual_missing_share": round(float(out[["ghi", "dni", "dhi"]].isna().any(axis=1).mean()), 5) if n else 0.0,
    }
    return out, report
