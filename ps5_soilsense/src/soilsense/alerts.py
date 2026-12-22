"""Underperformance alerts for the DISCOM desk (Stage 1 promise: catch faults early, human decides).

Expected output comes from weather physics, never from the same bill's export (a fault lowers export
too, so a bill-based estimate would hide the fault). For each bill after installation:

    ratio = metered generation / (physics energy for the bill x kWp)

The reference is the median ratio of the home's own earlier bills. A home without an earlier bill is not
judged: comparing it with its division flags wrong capacity records, not faults. A bill is low when ratio < (1 - drop) x reference; a home is flagged after
`consecutive_bills` low bills in a row. The alert goes to a person; nothing is switched off automatically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema
from .config import cfg


def bill_ratios(df: pd.DataFrame) -> pd.DataFrame:
    a = cfg()["alerts"]
    d = df[(df["install_frac"] >= a["min_install_frac"]) & (df["phys_post"] > 1)].copy()
    # a zero reading is a missed meter read (its own alert), and E > G is a meter fault: neither says
    # anything about the panels, so both are left out of the performance check
    d = d[d[schema.TARGET] > 0]
    for col in ("meter_suspect", "duplicate_bill"):
        if col in d.columns:
            d = d[~d[col].eq(True)]        # a missing flag is not a fault
    d["expected_kwh"] = d["phys_post"] * d["kwp_clean"]
    d["ratio"] = d[schema.TARGET] / d["expected_kwh"]
    return d.sort_values([schema.ID, schema.POSTING])


def flag_homes(df: pd.DataFrame) -> pd.DataFrame:
    """One row per home: flagged, first flagged bill date, bills checked."""
    a = cfg()["alerts"]
    d = bill_ratios(df)
    rows = []
    for cid, g in d.groupby(schema.ID, sort=False):
        ratios = g["ratio"].to_numpy(float)
        dates = g[schema.POSTING].to_numpy()
        div = str(g["division"].iloc[0])
        run, flagged_at, low_from, watch_at = 0, None, None, None
        for t in range(len(ratios)):
            hist = ratios[:t][np.isfinite(ratios[:t]) & (ratios[:t] > 0)]
            ref = float(np.median(hist)) if len(hist) >= a["min_reference_bills"] else np.nan
            low = np.isfinite(ref) and ratios[t] < (1 - a["drop_threshold"]) * ref
            run = run + 1 if low else 0
            if run == 1:
                low_from = dates[t]
                watch_at = watch_at if watch_at is not None else dates[t]
            if run >= a["consecutive_bills"]:
                flagged_at = dates[t]
                break
        rows.append({schema.ID: cid, "watch": watch_at is not None, "watch_at": watch_at,
                     "flagged": flagged_at is not None, "flagged_at": flagged_at,
                     "low_from": low_from if flagged_at is not None else None, "bills_checked": len(ratios),
                     "division": div, "kwp": float(g["kwp_clean"].iloc[0]),
                     "last_ratio": float(ratios[-1]) if len(ratios) else np.nan})
    return pd.DataFrame(rows)


def _score(f: pd.DataFrame, col: str, at: str) -> dict:
    faulty = f["fault_from"].notna()
    tp = int((f[col] & faulty).sum())
    fp = int((f[col] & ~faulty).sum())
    fn = int((~f[col] & faulty).sum())
    delay = (pd.to_datetime(f.loc[f[col] & faulty, at]) - pd.to_datetime(f.loc[f[col] & faulty, "fault_from"])).dt.days
    return {"flagged": int(f[col].sum()), "true_positive": tp, "false_positive": fp, "missed": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "median_days_to_flag": float(delay.median()) if len(delay) else None}


def score_against_truth(flags: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Synthetic twin only: precision, recall and delay of watch and alert against the injected faults.

    Only homes with at least two bills checked are scored (a single bill cannot show a drop)."""
    t = truth.set_index(schema.ID)
    f = flags.set_index(schema.ID).join(t[["fault_from"]], how="left")
    f = f[f["bills_checked"] >= 2]
    return {"homes": int(len(f)), "faulty_homes": int(f["fault_from"].notna().sum()),
            "watch": _score(f, "watch", "watch_at"), "alert": _score(f, "flagged", "flagged_at"),
            # keep the flat keys used by the summary line
            **{k: v for k, v in _score(f, "flagged", "flagged_at").items()}}
