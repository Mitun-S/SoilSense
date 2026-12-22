"""Feature table. Every feature is computable for a test home (no target is used here)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema

CATEGORICAL = ["circle", "division", "phase_supply_type", "ucrate_cat", "kwp_source", "town_key", "soil_class"]
PHYSICS_FEATURES = ["phys_post", "clear_post", "phys_soiled", "rain_mm", "soil_loss_mean", "temp_mean",
                    "e_over_phys", "i_over_phys", "e_over_clear", "base_over_phys", "home_e_over_phys",
                    "home_e_over_phys_max", "phys_level_hint"]
BAYES_FEATURES = ["bayes_mu", "bayes_phi", "g_bayes"]


def seasonal_index(frames: list[pd.DataFrame]) -> pd.Series:
    """Household use by calendar month relative to the yearly mean, from pre-install bills (import = use)."""
    pre = pd.concat([f.loc[f["install_frac"] <= 0, ["bill_month", schema.IMPORT, "bill_days"]] for f in frames])
    per_day = (pre[schema.IMPORT] / pre["bill_days"]).groupby(pre["bill_month"]).median()
    per_day = per_day.reindex(range(1, 13)).interpolate(limit_direction="both").fillna(per_day.mean())
    return (per_day / per_day.mean()).rename("season_idx")


def household_baseline(df: pd.DataFrame, season: pd.Series) -> pd.DataFrame:
    """Before/after signal: what this home used before solar, scaled to each bill's month and length.

    After installation import = use - self-use, so (baseline - import) estimates self-use,
    and export + that estimate brackets generation without ever seeing the generation meter.
    """
    out = df.copy()
    s = out["bill_month"].map(season).fillna(1.0)
    pre = out["install_frac"] <= 0
    per_day_norm = (out[schema.IMPORT] / out["bill_days"] / s).where(pre)
    base = per_day_norm.groupby(out[schema.ID]).transform("median")
    out["base_known"] = base.notna()
    out["base_per_day"] = base
    out["base_bill"] = base * out["bill_days"] * s
    out["self_use_proxy"] = (out["base_bill"] - out[schema.IMPORT]).clip(lower=0)
    out["g_balance"] = out[schema.EXPORT] + out["self_use_proxy"]
    return out


def build(df: pd.DataFrame, season: pd.Series) -> pd.DataFrame:
    out = household_baseline(df, season)
    e, i = out[schema.EXPORT], out[schema.IMPORT]
    kwp = out["kwp_clean"]
    ppk = (out["phys_post"] * kwp).replace(0, np.nan)
    out["e_per_kwp"] = e / kwp
    out["i_per_kwp"] = i / kwp
    out["e_over_phys"] = e / ppk
    out["i_over_phys"] = i / ppk
    out["e_over_clear"] = e / (out["clear_post"] * kwp).replace(0, np.nan)
    out["base_over_phys"] = out["base_bill"] / ppk
    out["export_positive"] = (e > 0).astype(int)
    post_rows = out["install_frac"] > 0
    ratio = out["e_over_phys"].where(post_rows & (e > 0))
    out["home_e_over_phys"] = ratio.groupby(out[schema.ID]).transform("median")
    out["home_e_over_phys_max"] = ratio.groupby(out[schema.ID]).transform("max")
    out["home_export_bills"] = (post_rows & (e > 0)).groupby(out[schema.ID]).transform("sum")
    out["phys_level_hint"] = out["phys_post"] * kwp * 0.92
    out["day_of_year"] = out[schema.POSTING].dt.dayofyear
    for c in CATEGORICAL:
        if c in out.columns:
            out[c] = out[c].astype("string").fillna("NA").astype("category")
    return out


BILL_FEATURES = [
    schema.EXPORT, schema.IMPORT, "e_per_kwp", "i_per_kwp", "export_positive", "kwp_clean", "kwp_lower_bound",
    "sanc_load", "bill_load", "new_kva_kw_load_md", "volt_lvl", "bill_days", "bill_month", "day_of_year",
    "install_frac", "days_since_install", "months_since_install", "days_since_gen_meter", "bill_seq",
    "home_export_bills", *CATEGORICAL,
]
# the before/after idea: what the home used before solar tells us how much it now uses itself
BASELINE_FEATURES = ["base_bill", "base_per_day", "self_use_proxy", "g_balance"]
GROUPS = {"bills": BILL_FEATURES, "baseline": BASELINE_FEATURES, "physics": PHYSICS_FEATURES + ["export_over_physics"],
          "bayes": BAYES_FEATURES}
# generation can only rise with these (used when the search turns monotone constraints on)
MONOTONE_UP = {schema.EXPORT, "phys_post", "kwp_clean", "g_balance", "g_bayes", "phys_level_hint", "clear_post"}


def feature_list(physics: bool = True, bayes: bool = True, baseline: bool = True) -> list[str]:
    cols = list(BILL_FEATURES)
    if baseline:
        cols += BASELINE_FEATURES
    if physics:
        cols += GROUPS["physics"]
    if bayes:
        cols += BAYES_FEATURES
    return cols


GATE_FEATURES = ["install_frac", "days_since_install", "days_since_gen_meter", "export_positive",
                 schema.EXPORT, schema.IMPORT, "bill_month", "bill_days", "base_bill", "self_use_proxy"]
