"""Day-1 data audit (report §5.4). Writes shares and counts only, never rows or ids.

It answers the questions that decide which branch of the pipeline is used, and stores the answers as
flags in reports/<mode>/audit.json so that clean.py adapts without anyone opening the data.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import io, schema
from .config import RunPaths, cfg


def _share(mask) -> float:
    mask = np.asarray(mask, dtype=bool)
    return round(float(mask.mean()), 4) if mask.size else 0.0


def _q(s: pd.Series, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    s = pd.Series(s).replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return {}
    return {f"p{int(q * 100)}": round(float(s.quantile(q)), 3) for q in qs}


def best_install_lag(df: pd.DataFrame) -> tuple[int, float]:
    """Lag d (days) for which 'posting > install + d' best separates bills with and without generation."""
    has = df[schema.TARGET].fillna(0) > 0
    inst = df[schema.NET_METER_DATE].fillna(df[schema.GEN_METER_DATE])
    ok = df[schema.POSTING].notna() & inst.notna()
    best = (0, -1.0)
    for d in range(-10, 31):
        pred = df[schema.POSTING] > inst + pd.Timedelta(days=d)
        acc = float((pred[ok] == has[ok]).mean()) if ok.any() else 0.0
        if acc > best[1] + 1e-9:
            best = (d, acc)
    return best[0], round(best[1], 4)


def run(paths: RunPaths) -> dict:
    data = io.load_all(paths)
    tr = data["train"].copy()
    te = data["test"]
    g, e, i = tr[schema.TARGET], tr[schema.EXPORT], tr[schema.IMPORT]
    inst = tr[schema.NET_METER_DATE].fillna(tr[schema.GEN_METER_DATE])
    after = tr[schema.POSTING] > inst
    post = g > 0
    lag, lag_acc = best_install_lag(tr)

    gross_full = (tr[schema.GROSS] - (i - e + g)).abs() <= 1.0
    gross_net = (tr[schema.GROSS] - (i - e).clip(lower=0).round()).abs() <= 1.0
    pack = tr.groupby(schema.ID)[schema.CAPACITY].first()
    kvah_gen_zero = _share(tr[schema.TARGET_KVAH].fillna(0) == 0)
    kvah_exp_zero = _share(tr["tot_exp_units_kvh"].fillna(0) == 0)

    srt = tr.sort_values([schema.ID, schema.POSTING])
    days = srt.groupby(schema.ID)[schema.POSTING].diff().dt.days
    # skipped month: does the next bill carry two months of readings? (pre-install import, all splits)
    allf = pd.concat([d[[schema.ID, schema.POSTING, schema.IMPORT, schema.NET_METER_DATE]] for d in data.values()])
    allf = allf.sort_values([schema.ID, schema.POSTING])
    gap_all = allf.groupby(schema.ID)[schema.POSTING].diff().dt.days
    pre = allf[schema.POSTING] < allf[schema.NET_METER_DATE]
    long_ = pre & (gap_all > cfg()["data"]["max_bill_days"])
    normal = pre & gap_all.between(25, 35)
    gap_ratio = (float(allf.loc[long_, schema.IMPORT].median() / allf.loc[normal, schema.IMPORT].median())
                 if long_.sum() >= 10 and normal.sum() >= 10 else None)

    numeric = [c for c, k in schema.COLUMNS.items() if k == "float" and c in tr.columns]
    quality = {
        "missing_share_by_column": {c: _share(tr[c].isna()) for c in schema.COLUMNS if c in tr.columns
                                    and tr[c].isna().any()},
        "negative_share_by_column": {c: _share(tr[c] < 0) for c in numeric if (tr[c] < 0).any()},
        "duplicate_bill_rows": int(tr.duplicated([schema.ID, schema.POSTING]).sum()),
        "both_meter_dates_missing_consumers": int(tr.groupby(schema.ID)[[schema.NET_METER_DATE, schema.GEN_METER_DATE]]
                                                  .first().isna().all(axis=1).sum()),
        "posting_range": [str(tr[schema.POSTING].min().date()), str(tr[schema.POSTING].max().date())],
        "install_range": [str(inst.min().date()) if inst.notna().any() else None,
                          str(inst.max().date()) if inst.notna().any() else None],
    }
    w = cfg()["weather"]
    quality["weather_window_covers_postings"] = bool(
        tr[schema.POSTING].min() - pd.Timedelta(days=cfg()["data"]["max_bill_days"]) >= pd.Timestamp(w["start"])
        and tr[schema.POSTING].max() <= pd.Timestamp(w["end"]))

    rep = {
        "mode": paths.mode,
        "H0_quality": quality,
        "rows": {s: int(len(d)) for s, d in data.items()},
        "consumers": {s: int(d[schema.ID].nunique()) for s, d in data.items()},
        "H1_install": {
            "net_meter_month_share": {str(k): round(float(v), 4) for k, v in
                                      inst.dt.to_period("M").value_counts(normalize=True).sort_index().items()},
            "zero_generation_share": _share(~post),
            "generation_when_posted_before_install_share": _share(post[~after & inst.notna()]),
            "zero_generation_after_install_share": _share(~post[after]),
            "best_lag_days": lag,
            "rule_accuracy_at_best_lag": lag_acc,
        },
        "H2_export_vs_generation": {
            "export_le_generation_share": _share((e <= g + 0.5)[post]),
            "export_over_generation_quantiles": _q((e / g)[post]),
            "export_positive_when_no_generation_share": _share((e > 0)[~post]),
            "export_positive_when_no_generation_after_install_share": _share((e > 0)[~post & after]),
        },
        "H3_gross": {
            "gross_eq_I_minus_E_plus_G_share": _share(gross_full),
            "gross_eq_net_I_minus_E_share_post_install": _share(gross_net[post]),
            "gross_eq_I_minus_E_plus_G_share_post_install": _share(gross_full[post]),
        },
        "H4_capacity": {
            "consumers": int(len(pack)),
            "pack_zero_share": _share(pack == 0),
            "pack_one_share": _share(pack == 1.0),
            "pack_over_100_share": _share(pack > 100),
            "pack_quantiles": _q(pack[pack > 0]),
            "sanc_load_missing_share": _share(tr.groupby(schema.ID)["sanc_load"].first().isna()),
        },
        "H5_kvah": {"generation_kvah_zero_share": kvah_gen_zero, "export_kvah_zero_share": kvah_exp_zero},
        "H6_level": {
            "generation_per_pack_kwp_month_quantiles_post_install": _q((g / tr[schema.CAPACITY].where(
                (tr[schema.CAPACITY] >= 0.5) & (tr[schema.CAPACITY] <= 15)))[post]),
        },
        "H7_billing": {
            "missing_posting_date_rows": int(tr[schema.POSTING].isna().sum()),
            "bill_gap_days_quantiles": _q(days),
            "long_gap_bill_share": _share((days > cfg()["data"]["max_bill_days"]).fillna(False)),
            "long_gap_import_over_normal_import": None if gap_ratio is None else round(gap_ratio, 3),
            "rows_per_consumer_quantiles": _q(tr.groupby(schema.ID).size()),
        },
        "H8_meters": {
            "gen_meter_date_missing_share": _share(tr[schema.GEN_METER_DATE].isna()),
            "gen_minus_net_meter_days_quantiles": _q((tr[schema.GEN_METER_DATE] - tr[schema.NET_METER_DATE]).dt.days),
        },
        "test_features": {
            "posted_after_install_share": _share(te[schema.POSTING] > te[schema.NET_METER_DATE].fillna(te[schema.GEN_METER_DATE])),
            "export_positive_share": _share(te[schema.EXPORT] > 0),
        },
    }
    flags = {
        "install_lag_days": int(lag),
        "use_install_rule": bool(lag_acc >= 0.9),
        "drop_kvah": bool(kvah_gen_zero > 0.95),
        "gross_is_net": bool(rep["H3_gross"]["gross_eq_net_I_minus_E_share_post_install"] >
                             rep["H3_gross"]["gross_eq_I_minus_E_plus_G_share_post_install"]),
        "capacity_needs_inference": bool(rep["H4_capacity"]["pack_zero_share"] + rep["H4_capacity"]["pack_one_share"] > 0.2),
        "export_is_lower_bound": bool(rep["H2_export_vs_generation"]["export_le_generation_share"] >= 0.95),
        "weather_window_ok": quality["weather_window_covers_postings"],
        # cumulative when a long-gap bill carries clearly more than one month of import
        "cumulative_gaps": bool(gap_ratio is None or gap_ratio > 1.4),
    }
    rep["flags"] = flags
    paths.ensure()
    (paths.reports / "audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"audit written to {paths.reports / 'audit.json'} (aggregates only)")
    print("flags: " + ", ".join(f"{k}={v}" for k, v in flags.items()))
    return rep


def load_flags(paths: RunPaths) -> dict:
    f = paths.reports / "audit.json"
    default = {"install_lag_days": int(cfg()["data"]["install_lag_days"]), "use_install_rule": True,
               "drop_kvah": True, "gross_is_net": True, "capacity_needs_inference": True, "export_is_lower_bound": True,
               "cumulative_gaps": True}
    if f.exists():
        default.update(json.loads(f.read_text(encoding="utf-8")).get("flags", {}))
    return default


def cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    run(RunPaths("synthetic" if a.synthetic else "real"))


if __name__ == "__main__":
    cli()
