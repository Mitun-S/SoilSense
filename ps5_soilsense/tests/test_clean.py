import numpy as np
import pandas as pd

from soilsense import clean, schema
from soilsense.config import cfg


def test_row_count_and_order_are_preserved(twin, cleaned):
    for s, raw in twin["splits"].items():
        out = cleaned[s]
        assert len(out) == len(raw)
        assert (out[schema.ID].astype(str).to_numpy() == raw[schema.ID].astype(str).to_numpy()).all()


def test_bill_windows(cleaned):
    c = cfg()["data"]
    for df in cleaned.values():
        assert df[schema.POSTING].notna().all()
        assert df["bill_days"].between(c["min_bill_days"], c["max_gap_days"]).all()
        assert (df.loc[~df["long_gap"], "bill_days"] <= c["max_bill_days"]).all()
        assert (df["window_start"] < df[schema.POSTING]).all()
        assert df["bill_month"].between(1, 12).all()
        assert df["weather_covered"].mean() > 0.99


def test_missing_posting_dates_are_filled_from_neighbours():
    df = pd.DataFrame({
        schema.ID: ["A", "A", "A"], schema.POSTING: pd.to_datetime(["2026-01-10", None, "2026-03-12"]),
        schema.NET_METER_DATE: pd.to_datetime(["2026-05-01"] * 3)})
    out = clean.bill_windows(df)
    assert out.loc[1, schema.POSTING] == pd.Timestamp("2026-02-09")
    assert bool(out.loc[1, "posting_filled"])


def test_install_features(cleaned):
    tr = cleaned["train"]
    assert tr["install_frac"].between(0, 1).all()
    rule_acc = ((tr["post_install_rule"]) == (tr[schema.TARGET] > 0))[~tr["gen_not_read"]].mean()
    assert rule_acc > 0.95


def test_install_inferred_when_both_meter_dates_are_missing():
    df = pd.DataFrame({
        schema.ID: ["B"] * 4, schema.POSTING: pd.to_datetime(["2026-03-10", "2026-04-10", "2026-05-10", "2026-06-10"]),
        schema.NET_METER_DATE: pd.NaT, schema.GEN_METER_DATE: pd.NaT, schema.EXPORT: [0, 0, 40.0, 90.0]})
    out = clean.install_features(clean.bill_windows(df), lag_days=0)
    assert (out["install_source"].iloc[2:] == "first_export_bill").all()
    assert out["post_install_rule"].tolist() == [False, False, True, True]


def test_capacity_cleaning_recovers_true_size(cleaned, twin):
    tr = cleaned["train"].groupby(schema.ID)[["kwp_clean", "kwp_source"]].first().join(
        twin["hidden"].set_index(schema.ID)["kwp_true"])
    c = cfg()["data"]
    assert tr["kwp_clean"].between(c["kwp_min"], c["kwp_max"]).all()
    rel = (tr["kwp_clean"] / tr["kwp_true"] - 1).abs()
    assert (rel <= 0.35).mean() > 0.75
    rec = tr["kwp_source"].isin(["recorded", "recorded_watts"])
    assert (rel[rec] <= 0.10).mean() > 0.95          # a trusted recorded value is the true size
    assert set(tr["kwp_source"]) <= {"recorded", "recorded_watts", "recorded_ambiguous", "sanctioned_load", "inferred"}


def test_physics_features_are_consistent(cleaned):
    tr = cleaned["train"]
    assert (tr["phys_post"] >= 0).all()
    assert (tr["clear_post"] + 1e-9 >= tr["phys_post"]).all()
    assert (tr.loc[tr["install_frac"] == 0, "phys_post"] == 0).all()
    assert tr["match_level"].isin(["division", "sub_division", "code", "circle", "state"]).all()


def test_flags(cleaned):
    tr = cleaned["train"]
    assert tr["meter_suspect"].mean() < 0.05
    assert "meter_suspect" not in cleaned["test"].columns          # needs the target
    assert np.allclose(tr["consumption"], tr[schema.IMPORT] - tr[schema.EXPORT] + tr[schema.TARGET])


def test_skipped_month_window_covers_the_whole_gap():
    df = pd.DataFrame({schema.ID: ["C"] * 3, schema.NET_METER_DATE: pd.Timestamp("2026-05-01"),
                       schema.POSTING: pd.to_datetime(["2026-01-10", "2026-02-10", "2026-04-12"])})
    assert clean.bill_windows(df, cumulative_gaps=True)["bill_days"].tolist() == [30, 31, 61]
    assert clean.bill_windows(df, cumulative_gaps=False)["bill_days"].tolist() == [30, 31, 45]
