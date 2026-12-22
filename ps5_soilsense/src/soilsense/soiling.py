"""Soiling layer (S5): Kimber dry-day model with real rain, HSU deposition model with PM2.5/PM10."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib

from .config import cfg


def kimber_loss(rain_mm_hourly: pd.Series, rate_per_day: float) -> pd.Series:
    """Fractional soiling loss per hour (0 = clean). Rain >= threshold in 24 h resets it."""
    s = cfg()["soiling"]
    return pvlib.soiling.kimber(
        rain_mm_hourly,
        cleaning_threshold=s["kimber_cleaning_threshold_mm"],
        soiling_loss_rate=rate_per_day,
        grace_period=s["kimber_grace_days"],
        max_soiling=s["kimber_max_loss"],
    )


def hsu_ratio(rain_mm_hourly: pd.Series, tilt: float, pm25: float | pd.Series, pm10: float | pd.Series) -> pd.Series:
    """Soiling ratio (1 = clean) from the HSU model (Coello & Boyle 2019)."""
    s = cfg()["soiling"]
    idx = rain_mm_hourly.index
    pm25_s = pm25 if isinstance(pm25, pd.Series) else pd.Series(float(pm25), index=idx)
    pm10_s = pm10 if isinstance(pm10, pd.Series) else pd.Series(float(pm10), index=idx)
    # pvlib wants concentrations in g/m^3
    return pvlib.soiling.hsu(
        rain_mm_hourly,
        cleaning_threshold=s["hsu_rain_threshold_mm_h"],
        surface_tilt=tilt,
        pm2_5=pm25_s * 1e-6,
        pm10=pm10_s * 1e-6,
        depo_veloc={"2_5": s["hsu_v25"], "10": s["hsu_v10"]},
        rain_accum_period=pd.Timedelta("1h"),
    )


def prior_rate(soil_class: str) -> float:
    return float(cfg()["soiling"]["rate_by_class"].get(soil_class, 0.002))


def cleaning_interval_days(clean_cost_inr: float, rate_per_day: float, value_inr_per_day: float) -> float:
    """T* = sqrt(2c / (r v)): the interval that minimises cleaning cost plus lost energy (report §12)."""
    if rate_per_day <= 0 or value_inr_per_day <= 0:
        return float("inf")
    return float(np.sqrt(2.0 * clean_cost_inr / (rate_per_day * value_inr_per_day)))


def cleaning_daily_cost(clean_cost_inr: float, rate_per_day: float, value_inr_per_day: float, t_days: float) -> float:
    return clean_cost_inr / t_days + rate_per_day * value_inr_per_day * t_days / 2.0


def pm_scenarios() -> dict[str, dict[str, float]]:
    return {k: {"pm25": float(v["pm25"]), "pm10": float(v["pm10"])} for k, v in cfg()["soiling"]["pm_scenarios"].items()}


def hsu_monthly_loss(rain_mm_hourly: pd.Series, tilt: float, pm25: float, pm10: float) -> pd.Series:
    """Mean soiling loss (1 - ratio) per calendar month from the HSU model at fixed PM levels."""
    ratio = hsu_ratio(rain_mm_hourly, tilt, pm25, pm10)
    loss = 1.0 - ratio
    return loss.groupby(loss.index.month).mean().rename("hsu_loss")


def hsu_scenario_table(rain_mm_hourly: pd.Series, tilt: float) -> pd.DataFrame:
    """Monthly HSU loss for the clean / typical / polluted PM scenarios (columns) - an air-quality what-if."""
    return pd.DataFrame({name: hsu_monthly_loss(rain_mm_hourly, tilt, v["pm25"], v["pm10"])
                         for name, v in pm_scenarios().items()})
