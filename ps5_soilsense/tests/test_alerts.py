import pandas as pd

from soilsense import alerts, schema


def _home(cid, ratios):
    n = len(ratios)
    return pd.DataFrame({
        schema.ID: cid, "division": "D1", "kwp_clean": 2.0, "install_frac": 1.0, "phys_post": 100.0,
        schema.POSTING: pd.date_range("2026-05-10", periods=n, freq="30D"),
        schema.TARGET: [200.0 * r for r in ratios]})


def test_watch_then_alert_on_a_lasting_drop():
    f = alerts.flag_homes(_home("A", [0.9, 0.9, 0.5, 0.5, 0.5]))
    row = f.iloc[0]
    assert row["watch"] and row["flagged"]
    assert row["watch_at"] == pd.Timestamp("2026-07-09") and row["flagged_at"] == pd.Timestamp("2026-08-08")


def test_no_alert_for_normal_noise_or_unread_meter():
    f = alerts.flag_homes(pd.concat([_home("B", [0.9, 0.95, 0.85, 0.92]), _home("C", [0.9, 0.0, 0.9, 0.88])]))
    assert not f["flagged"].any() and not f["watch"].any()


def test_scoring_against_injected_faults():
    flags = pd.DataFrame({schema.ID: ["A", "B", "C"], "watch": [True, True, False], "flagged": [True, False, False],
                          "watch_at": pd.to_datetime(["2026-07-01", "2026-07-01", None]),
                          "flagged_at": pd.to_datetime(["2026-08-01", None, None]), "bills_checked": [4, 4, 4]})
    truth = pd.DataFrame({schema.ID: ["A", "B", "C"], "fault_from": pd.to_datetime(["2026-06-20", None, "2026-07-01"])})
    s = alerts.score_against_truth(flags, truth)
    assert s["alert"]["precision"] == 1.0 and s["alert"]["recall"] == 0.5
    assert s["watch"]["precision"] == 0.5


def test_home_that_is_steadily_low_is_not_a_fault():
    """A constant low ratio means a wrong capacity record; only a drop from the home's own level counts."""
    f = alerts.flag_homes(_home("D", [0.45, 0.46, 0.44, 0.45]))
    assert not f["watch"].any() and not f["flagged"].any()


def test_a_missing_meter_flag_does_not_hide_the_home():
    a = _home("E", [0.9, 0.9, 0.4, 0.4]).assign(meter_suspect=False)
    b = _home("F", [0.9, 0.9, 0.4, 0.4])                                 # no flag column, NaN once joined
    f = alerts.flag_homes(pd.concat([a, b]))
    assert len(f) == 2 and f["flagged"].all()
