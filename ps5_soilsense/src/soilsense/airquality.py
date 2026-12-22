"""Optional live PM2.5 / PM10 from the CPCB real-time feed on data.gov.in.

Needs a free key in the DATA_GOV_IN_KEY environment variable (or in a gitignored .env file next to
the repository). Without a key, or when the feed is down, the configured PM scenario is used instead.
Only a city name is sent; no consumer data is involved.
"""
from __future__ import annotations

import os
from pathlib import Path

import requests

from .config import PKG_ROOT, cfg, offline
from .soiling import pm_scenarios

RESOURCE = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"


def _key() -> str | None:
    name = cfg()["soiling"]["live_pm_env"]
    if os.environ.get(name):
        return os.environ[name].strip()
    for env_file in (PKG_ROOT / ".env", PKG_ROOT.parent / ".env"):
        if env_file.exists():
            for line in Path(env_file).read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(f"{name}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def live_pm(city: str, timeout: int = 20) -> dict | None:
    """Mean PM2.5 and PM10 over the city's CPCB stations right now, or None."""
    key = _key()
    if not key or offline():
        return None
    try:
        r = requests.get(RESOURCE, timeout=timeout, params={
            "api-key": key, "format": "json", "limit": 500, "filters[state]": "Odisha", "filters[city]": city})
        r.raise_for_status()
        recs = r.json().get("records", [])
    except Exception:
        return None
    vals: dict[str, list[float]] = {"PM2.5": [], "PM10": []}
    for rec in recs:
        pid, avg = rec.get("pollutant_id"), rec.get("avg_value", rec.get("pollutant_avg"))
        if pid in vals:
            try:
                vals[pid].append(float(avg))
            except (TypeError, ValueError):
                continue
    if not vals["PM2.5"] or not vals["PM10"]:
        return None
    return {"pm25": sum(vals["PM2.5"]) / len(vals["PM2.5"]), "pm10": sum(vals["PM10"]) / len(vals["PM10"]),
            "stations": len(vals["PM2.5"]), "source": "CPCB via data.gov.in (live)"}


def pm_for(city: str, scenario: str = "typical") -> dict:
    live = live_pm(city)
    if live:
        return live
    s = pm_scenarios()[scenario]
    return {**s, "stations": 0, "source": f"scenario: {scenario}"}
