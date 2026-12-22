"""Bill cleaning (report §5.3, B1-B6). Only features available in test are used to build inputs;
targets are used only for training labels and training-row filters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import physics, schema
from .config import cfg
from .geo import assign_towns


def bill_windows(df: pd.DataFrame, cumulative_gaps: bool = True) -> pd.DataFrame:
    """B5: bill period = gap between consecutive posting dates (first bill 30 days).

    When a month is skipped, the next bill's meter readings cover the whole gap (the audit checks this
    on import, which is in every split), so the window is the true gap up to max_gap_days; otherwise
    gaps are clipped to max_bill_days.
    """
    c = cfg()["data"]
    original_index = df.index
    out = df.reset_index(drop=True)
    out["_order"] = np.arange(len(out))
    out = out.sort_values([schema.ID, schema.POSTING, "_order"], na_position="last")
    # fill the few missing posting dates: put each one into the widest gap of that home's monthly
    # sequence (where a bill is visibly missing), else 30 days after its last known bill
    miss = out[schema.POSTING].isna()
    out["posting_filled"] = miss
    for cid in out.loc[miss, schema.ID].unique():
        rows = out.index[(out[schema.ID] == cid) & miss]
        known = sorted(out.loc[(out[schema.ID] == cid) & ~miss, schema.POSTING])
        for r in rows:
            if len(known) >= 2:
                gaps = [(known[k + 1] - known[k], k) for k in range(len(known) - 1)]
                width, k = max(gaps)
                if width.days > c["max_bill_days"]:
                    fill = (known[k] + width / 2).normalize()
                else:
                    fill = known[-1] + pd.Timedelta(days=30)
            elif known:
                fill = known[-1] + pd.Timedelta(days=30)
            else:
                fill = pd.NaT
            out.loc[r, schema.POSTING] = fill
            if pd.notna(fill):
                known = sorted([*known, fill])
    # a home with no posting date at all: its net-meter date, else the middle of the weather window
    w = cfg()["weather"]
    mid = pd.Timestamp(w["start"]) + (pd.Timestamp(w["end"]) - pd.Timestamp(w["start"])) / 2
    out[schema.POSTING] = out[schema.POSTING].fillna(out[schema.NET_METER_DATE]).fillna(mid.normalize())
    out = out.sort_values([schema.ID, schema.POSTING, "_order"])
    gap = out.groupby(schema.ID)[schema.POSTING].diff().dt.days
    cap = c["max_gap_days"] if cumulative_gaps else c["max_bill_days"]
    out["long_gap"] = gap > c["max_bill_days"]
    out["bill_days"] = gap.fillna(c["first_bill_days"]).clip(c["min_bill_days"], cap)
    out["window_start"] = out[schema.POSTING] - pd.to_timedelta(out["bill_days"], unit="D")
    out["bill_month"] = (out[schema.POSTING] - pd.Timedelta(days=15)).dt.month
    out["bill_seq"] = out.groupby(schema.ID).cumcount()
    # two bills on the same posting date (re-issued bill); kept, flagged, and excluded from training labels
    out["duplicate_bill"] = out.duplicated([schema.ID, schema.POSTING], keep="first")
    out["weather_covered"] = (out["window_start"] >= pd.Timestamp(w["start"])) & (
        out[schema.POSTING] <= pd.Timestamp(w["end"]) + pd.Timedelta(days=1))
    out = out.sort_values("_order").drop(columns="_order")
    out.index = original_index
    return out


def install_features(df: pd.DataFrame, lag_days: int) -> pd.DataFrame:
    """Installation timing from the meter dates; if both dates are missing, from the first bill with export.

    Export is known for test homes too, so the inferred date never uses the generation target.
    """
    out = df.copy()
    inst = out[schema.NET_METER_DATE].fillna(out[schema.GEN_METER_DATE])
    out["install_source"] = np.where(out[schema.NET_METER_DATE].notna(), "net_meter",
                                     np.where(out[schema.GEN_METER_DATE].notna(), "gen_meter", "none"))
    first_export = (out["window_start"].where(out[schema.EXPORT] > 0)).groupby(out[schema.ID]).transform("min")
    need = inst.isna() & first_export.notna()
    inst = inst.where(~need, first_export)
    out.loc[need, "install_source"] = "first_export_bill"
    out["install_date"] = inst
    out["install_known"] = inst.notna()
    eff = inst + pd.Timedelta(days=lag_days)
    out["days_since_install"] = (out[schema.POSTING] - eff).dt.days
    out["install_frac"] = (out["days_since_install"] / out["bill_days"]).clip(0, 1).fillna(0.0)
    out["post_install_rule"] = (out["days_since_install"] > 0) & out["install_known"]
    gen_gap = (out[schema.POSTING] - out[schema.GEN_METER_DATE]).dt.days
    out["days_since_gen_meter"] = gen_gap
    out["months_since_install"] = (out["days_since_install"] / 30.4).clip(lower=-12)
    return out


def physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """B6: join each bill to its town's weather and integrate physics over the exact bill days."""
    w = cfg()["weather"]
    out = assign_towns(df)
    for col in ("phys_clean", "phys_soiled", "phys_clear", "rain_mm", "soil_loss_mean", "temp_mean"):
        out[col] = np.nan
    for key, idx in out.groupby("town_key").groups.items():
        daily = physics.town_daily(key, w["start"], w["end"])
        part = out.loc[idx]
        sums = physics.window_sums(daily, part["window_start"], part[schema.POSTING],
                                   ["ac_clean", "ac_soiled", "ac_clear", "rain_mm", "soil_loss", "temp_air"])
        out.loc[idx, "phys_clean"] = sums["ac_clean"].to_numpy()
        out.loc[idx, "phys_soiled"] = sums["ac_soiled"].to_numpy()
        out.loc[idx, "phys_clear"] = sums["ac_clear"].to_numpy()
        out.loc[idx, "rain_mm"] = sums["rain_mm"].to_numpy()
        nd = part["bill_days"].to_numpy()
        out.loc[idx, "soil_loss_mean"] = sums["soil_loss"].to_numpy() / nd
        out.loc[idx, "temp_mean"] = sums["temp_air"].to_numpy() / nd
    # energy per kWp expected in the part of the bill after installation
    out["phys_post"] = out["phys_soiled"] * out["install_frac"]
    out["clear_post"] = out["phys_clear"] * out["install_frac"]
    return out


def clean_capacity(df: pd.DataFrame) -> pd.DataFrame:
    """B4: kWp from the capacity field when plausible, else sanctioned load, else a physics lower bound.

    The lower bound uses export only (E <= G <= clear-sky max x kWp), which is known for test homes too.
    """
    c = cfg()["data"]
    out = df.copy()
    lb_row = out[schema.EXPORT] / out["clear_post"].where(out["clear_post"] > 5)
    kwp_lb = lb_row.groupby(out[schema.ID]).transform("max").fillna(0.0)
    out["kwp_lower_bound"] = kwp_lb

    pack = out[schema.CAPACITY].copy()
    watts = (pack > 100) & (pack < 20000)
    pack = pack.where(~watts, pack / 1000.0)
    sanc = out["sanc_load"]
    plausible = pack.between(c["kwp_min"], c["kwp_max"])
    # a real 1 kW home exports well under 60% of the clear-sky maximum of 1 kWp in its best bill
    ambiguous_one = (out[schema.CAPACITY] == 1.0) & (sanc >= 2)
    placeholder_one = ambiguous_one & (kwp_lb > 0.6)

    kwp = pd.Series(np.nan, index=out.index)
    src = pd.Series("inferred", index=out.index, dtype="object")
    use_pack = plausible & ~placeholder_one & (pack >= 0.9 * kwp_lb)
    kwp[use_pack] = pack[use_pack]
    src[use_pack & watts] = "recorded_watts"
    src[use_pack & ~watts] = "recorded"
    src[use_pack & ambiguous_one] = "recorded_ambiguous"
    use_sanc = kwp.isna() & sanc.between(c["kwp_min"], c["kwp_max"]) & (sanc >= 0.9 * kwp_lb)
    kwp[use_sanc] = sanc[use_sanc]
    src[use_sanc] = "sanctioned_load"
    rest = kwp.isna()
    inferred = np.ceil(np.maximum(kwp_lb * 1.25, 1.0) * 2) / 2
    kwp[rest] = inferred[rest]
    out["kwp_clean"] = kwp.clip(c["kwp_min"], c["kwp_max"])
    out["kwp_source"] = src
    return out


def flags(df: pd.DataFrame) -> pd.DataFrame:
    """Meter checks from the Stage 1 risk table. Inputs only (no target)."""
    out = df.copy()
    cap = out["clear_post"] * out["kwp_clean"] * cfg()["physics"]["upper_bound_factor"]
    out["export_over_physics"] = (out[schema.EXPORT] > cap) & (out["clear_post"] > 0)
    out["export_before_install"] = (out[schema.EXPORT] > 0) & (out["install_frac"] <= 0)
    if schema.TARGET in out.columns:
        g = out[schema.TARGET]
        out["meter_suspect"] = (out[schema.EXPORT] > g + 1.0) & (g > 0)  # E > G is impossible on a good meter
        out["gen_not_read"] = (g <= 0) & (out[schema.EXPORT] > 0)        # export without a generation reading
    return out


def run(df: pd.DataFrame, lag_days: int = 0, cumulative_gaps: bool = True) -> pd.DataFrame:
    """B1-B6 in order. Row count and row order are preserved (every test bill gets an estimate)."""
    out = bill_windows(df, cumulative_gaps=cumulative_gaps)
    out = install_features(out, lag_days)
    out = physics_features(out)
    out = clean_capacity(out)
    out = flags(out)
    if schema.TARGET in out.columns:
        out["consumption"] = out[schema.IMPORT] - out[schema.EXPORT] + out[schema.TARGET]
        out["self_use"] = (out[schema.TARGET] - out[schema.EXPORT]).clip(lower=0)
    return out
