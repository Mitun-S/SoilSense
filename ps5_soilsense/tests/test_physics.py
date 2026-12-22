import numpy as np
import pandas as pd
import pytest

from soilsense import physics, validate_physics, weather
from soilsense.config import cfg


def test_l0_every_equation_matches_its_closed_form():
    res = validate_physics.l0_reference_points()
    bad = {k: v for k, v in res["checks"].items() if not v["passed"]}
    assert res["passed"], bad


def test_l1_soiling_and_cleaning_rule():
    res = validate_physics.l1_soiling()
    bad = {k: v for k, v in res["checks"].items() if not v["passed"]}
    assert res["passed"], bad


def test_inverter_limit_matches_dc_ac_ratio():
    p = cfg()["physics"]
    assert physics.inverter_dc_limit_w() * p["inverter_eta_nom"] == pytest.approx(1000 / p["dc_ac_ratio"])


def test_physics_tag_is_stable_and_short():
    assert physics.physics_tag() == physics.physics_tag()
    assert len(physics.physics_tag()) == 8


def test_window_sums_equal_brute_force():
    idx = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    rng = np.random.default_rng(0)
    daily = pd.DataFrame({"a": rng.random(len(idx)), "b": rng.random(len(idx))}, index=idx)
    starts = pd.Series(pd.to_datetime(["2026-01-05", "2026-02-01", "2026-03-10"]))
    ends = pd.Series(pd.to_datetime(["2026-02-04", "2026-03-03", "2026-03-31"]))
    got = physics.window_sums(daily, starts, ends, ["a", "b"])
    for i in range(3):
        brute = daily.loc[starts[i]: ends[i] - pd.Timedelta(days=1)].sum()
        assert got.loc[i, "a"] == pytest.approx(brute["a"])
        assert got.loc[i, "b"] == pytest.approx(brute["b"])


def test_town_daily_is_physical():
    w = cfg()["weather"]
    d = physics.town_daily("bhubaneswar", w["start"], w["end"])
    assert {"ac_clean", "ac_soiled", "ac_clear", "poa", "soil_loss", "rain_mm", "temp_air"} <= set(d.columns)
    assert (d["ac_clear"] + 1e-9 >= d["ac_clean"]).all()
    assert (d["ac_soiled"] <= d["ac_clean"] + 1e-9).all()
    assert d["soil_loss"].between(0, cfg()["soiling"]["kimber_max_loss"]).all()
    per_day = d["ac_clean"].mean()
    assert 2.5 < per_day < 4.8                       # kWh/kWp/day in coastal Odisha
    monsoon = d[d.index.month.isin([7, 8])]["ac_clean"].mean()
    dry = d[d.index.month.isin([3, 4])]["ac_clean"].mean()
    assert monsoon < dry                             # the season the thumb rule misses


def test_monthly_climatology_bands_are_ordered():
    c = physics.monthly_climatology("bhubaneswar")
    assert list(c.index) == list(range(1, 13))
    assert (c["p10"] <= c["p50"]).all() and (c["p50"] <= c["p90"]).all()
    assert 1150 < c["p50"].sum() < 1500


def test_weather_qc_on_a_made_up_day():
    idx = pd.date_range("2026-03-01", periods=48, freq="h", tz="UTC")
    hours = idx.hour.to_numpy()
    sun = np.clip(np.sin((hours - 0.5) / 12 * np.pi), 0, None)   # rough Odisha daytime (UTC+5:30)
    df = pd.DataFrame({"ghi": 800 * sun, "dni": 600 * sun, "dhi": 150 * sun, "temp_air": 28.0,
                       "wind_speed": 2.0, "precip_mm": 0.0}, index=idx)
    df.iloc[5, df.columns.get_loc("ghi")] = -999.0               # missing code
    df.iloc[20, df.columns.get_loc("ghi")] = 900.0               # sunlight reported at night
    out, rep = weather.qc(df, 20.3, 85.8)
    assert out.iloc[20]["ghi"] == 0.0                            # night is zeroed
    assert out[["ghi", "dni", "dhi"]].notna().all().all()        # gaps filled
    assert rep["hours"] == 48 and rep["missing_share"] > 0


def test_physics_checks_report_written_by_pipeline_has_l0_to_l3():
    res = {"L0": validate_physics.l0_reference_points(), "L1": validate_physics.l1_soiling(),
           "L3": validate_physics.l3_weather_qc()}
    assert res["L0"]["passed"] and res["L1"]["passed"]
    assert res["L3"]["passed"] in (True, None)
