import numpy as np
import pandas as pd
import pytest

from soilsense import airquality, soiling


def test_prior_rates_follow_the_classes():
    assert soiling.prior_rate("industrial") > soiling.prior_rate("coastal") > soiling.prior_rate("urban") \
        > soiling.prior_rate("hill")
    assert soiling.prior_rate("unknown") == pytest.approx(0.002)


def test_cleaning_interval_formula():
    assert soiling.cleaning_interval_days(20, 0.002, 30) == pytest.approx(np.sqrt(2 * 20 / (0.002 * 30)))
    assert soiling.cleaning_interval_days(20, 0.0, 30) == float("inf")
    t = soiling.cleaning_interval_days(200, 0.003, 25)
    assert soiling.cleaning_daily_cost(200, 0.003, 25, t) <= soiling.cleaning_daily_cost(200, 0.003, 25, t * 1.3)


def test_hsu_scenarios_rank_by_pollution():
    idx = pd.date_range("2026-01-01", periods=24 * 120, freq="h", tz="UTC")
    rain = pd.Series(0.0, index=idx)
    rain[idx.day == 15] = 2.0
    tab = soiling.hsu_scenario_table(rain, tilt=20)
    assert list(tab.columns) == ["clean", "typical", "polluted"]
    assert (tab["clean"] <= tab["typical"]).all() and (tab["typical"] <= tab["polluted"]).all()
    assert (tab.to_numpy() >= 0).all() and (tab.to_numpy() < 0.5).all()


def test_air_quality_falls_back_without_a_key(monkeypatch):
    monkeypatch.delenv("DATA_GOV_IN_KEY", raising=False)
    monkeypatch.setattr(airquality, "_key", lambda: None)
    pm = airquality.pm_for("Bhubaneswar", "typical")
    assert pm["source"] == "scenario: typical" and pm["pm25"] > 0
