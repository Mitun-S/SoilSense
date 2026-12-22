"""Property tests: invariants that must hold for any input, not just the twin."""
import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from soilsense import clean, physics, schema, weather
from soilsense.config import cfg
from soilsense.geo import match_town

FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@FAST
@given(st.lists(st.tuples(st.integers(0, 80), st.integers(1, 45)), min_size=1, max_size=12))
def test_window_sums_match_brute_force(windows):
    idx = pd.date_range("2026-01-01", periods=140, freq="D")
    vals = np.arange(len(idx), dtype=float) % 7 + 0.5
    daily = pd.DataFrame({"a": vals}, index=idx)
    starts = pd.Series([idx[s] for s, _ in windows])
    ends = pd.Series([idx[s] + pd.Timedelta(days=n) for s, n in windows])
    got = physics.window_sums(daily, starts, ends, ["a"])["a"].to_numpy()
    for k, (s, n) in enumerate(windows):
        assert np.isclose(got[k], vals[s:s + n].sum())


@FAST
@given(st.lists(st.one_of(st.none(), st.integers(0, 360)), min_size=1, max_size=14),
       st.integers(1, 3))
def test_bill_windows_invariants(offsets, homes):
    rows = []
    for h in range(homes):
        for o in offsets:
            rows.append({schema.ID: f"H{h}",
                         schema.POSTING: pd.NaT if o is None else pd.Timestamp("2025-10-01") + pd.Timedelta(days=o),
                         schema.NET_METER_DATE: pd.Timestamp("2026-05-01")})
    df = pd.DataFrame(rows)
    out = clean.bill_windows(df)
    c = cfg()["data"]
    assert len(out) == len(df) and (out.index == df.index).all()
    assert out[schema.POSTING].notna().all()
    assert out["bill_days"].between(c["min_bill_days"], c["max_gap_days"]).all()
    assert (out["window_start"] < out[schema.POSTING]).all()
    assert (out[schema.ID] == df[schema.ID]).all()


@FAST
@given(st.lists(st.tuples(st.sampled_from([0.0, 1.0, 2.0, 3.3, 3300.0, 45.0, np.nan]),
                          st.sampled_from([np.nan, 1.0, 2.0, 5.0, 30.0]),
                          st.floats(0, 600)), min_size=1, max_size=8))
def test_capacity_always_in_range(homes):
    rows = []
    for k, (pack, sanc, e) in enumerate(homes):
        for m in range(3):
            rows.append({schema.ID: f"H{k}", schema.CAPACITY: pack, "sanc_load": sanc,
                         schema.EXPORT: e * (m + 1) / 3, "clear_post": 180.0 * (m > 0)})
    out = clean.clean_capacity(pd.DataFrame(rows))
    c = cfg()["data"]
    assert out["kwp_clean"].between(c["kwp_min"], c["kwp_max"]).all()
    assert out["kwp_source"].notna().all()
    watts = out[schema.CAPACITY] == 3300.0
    assert (out.loc[watts & (out["kwp_source"] == "recorded_watts"), "kwp_clean"] == 3.3).all()


@FAST
@given(st.text(max_size=40), st.one_of(st.none(), st.text(max_size=30)), st.one_of(st.none(), st.text(max_size=30)))
def test_town_matching_never_fails(div, circle, sub):
    key, level = match_town(div, circle, sub)
    assert level in {"division", "sub_division", "code", "circle", "state"}
    assert key


@FAST
@given(st.lists(st.floats(0, 1100), min_size=24, max_size=24), st.floats(5, 45), st.floats(0, 12))
def test_ac_output_is_bounded_and_monotone(ghi, temp, wind):
    idx = pd.date_range("2026-04-10", periods=24, freq="h", tz="UTC")
    sp = physics.pvlib.solarposition.get_solarposition(idx + pd.Timedelta(minutes=30), 20.3, 85.8)
    g = np.asarray(ghi) * (sp["apparent_elevation"].to_numpy() > 0)
    dni, dhi = g * 0.6, g * 0.35
    e0 = physics.pvlib.irradiance.get_extra_radiation(idx).to_numpy()
    args = (sp["zenith"].to_numpy(), sp["apparent_zenith"].to_numpy(), sp["azimuth"].to_numpy(), e0, 20.0)
    ac = physics.ac_per_kwp(g, dni, dhi, np.full(24, temp), np.full(24, wind), *args)
    cap = 1.0 / cfg()["physics"]["dc_ac_ratio"] + 1e-9
    assert (ac >= 0).all() and (ac <= cap).all()          # never above the inverter rating
    # more diffuse light never gives less energy (direct light is left as is: Hay-Davies moves sky light
    # towards the sun when DNI grows, which can lower output a little at grazing angles, by design)
    more = physics.ac_per_kwp(g + 50 * (g > 0), dni, dhi + 50 * (g > 0), np.full(24, temp), np.full(24, wind), *args)
    assert (more + 1e-9 >= ac).all()
    hotter = physics.ac_per_kwp(g, dni, dhi, np.full(24, temp + 10), np.full(24, wind), *args)
    assert (hotter <= ac + 1e-9).all()                    # hotter cells never give more energy


@FAST
@given(st.lists(st.one_of(st.just(-999.0), st.floats(0, 1000)), min_size=72, max_size=72))
def test_weather_qc_leaves_no_gaps_or_negatives(series):
    idx = pd.date_range("2026-02-01", periods=72, freq="h", tz="UTC")
    s = pd.Series(series, index=idx)
    df = pd.DataFrame({"ghi": s, "dni": s * 0.7, "dhi": s * 0.3, "temp_air": 27.0, "wind_speed": 2.0,
                       "precip_mm": 0.0}, index=idx)
    df.loc[df["ghi"] < 0, ["dni", "dhi"]] = -999.0
    try:
        out, rep = weather.qc(df, 20.3, 85.8)
    except ValueError as err:                             # an hour of day with no value at all: refuse loudly
        assert "weather unusable" in str(err)
        return
    for c in ("ghi", "dni", "dhi"):
        assert out[c].notna().all()
        assert (out[c] >= 0).all()
    assert 0 <= rep["missing_share"] <= 1
