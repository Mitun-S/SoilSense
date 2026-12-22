import numpy as np
import pandas as pd
import pytest

from trafolife import core, thermal, twin


def test_iec_reference_points():
    v = thermal.verify()
    assert v["passed"] and v["rated_hot_spot"] == 98.0 and v["ode_1p2"] == pytest.approx(131.405, abs=0.001)


def test_wear_rises_with_load():
    air = 30 + 6 * np.sin(np.arange(24 * 5) * 2 * np.pi / 24)
    t = thermal.window_table(air, np.array([0.6, 1.0, 1.4]), thermal.day_shapes(3, 1))
    assert (np.diff(t["ageing"]) > 0).all() and (t["ageing_p90"] >= t["ageing"] - 1e-9).all()


def test_nothing_after_the_cut_off_changes_the_features(tmp_path):
    f = twin.write(tmp_path)
    rec = pd.concat([core.records(f, "train"), core.records(f, "val")])
    start, units = pd.Timestamp("2026-04-01"), sorted(rec["unit"].unique())[:80]
    later = rec["date"] >= start
    changed = rec.assign(note=rec["note"].where(~later, "oil leak fuse blown"), kind=rec["kind"].where(~later, "breakdown"))
    pd.testing.assert_frame_equal(core.features(units, rec, start), core.features(units, changed, start))
    t = core.NoteText().fit(rec.loc[~later, "note"])
    pd.testing.assert_frame_equal(t.transform(units, rec, start), t.transform(units, changed, start))


def test_links_are_right_when_made(tmp_path):
    f = twin.write(tmp_path)
    m = pd.read_parquet(f / "reference" / "dt_master.parquet")
    u = pd.DataFrame({"unit": [f"M-{9000 + i}" for i in range(200)], "place": [f"{m.dt_name[i]} {m.feeder_name[i]}".lower() for i in range(200)]})
    k = core.link(u, m)
    made = k["row"] >= 0
    assert made.mean() > 0.5 and (k.loc[made, "row"].to_numpy() == np.arange(200)[made]).mean() > 0.95


def test_recall_by_hand():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    assert core.recall_at(y, y.astype(float), 0.2) == 1.0
    assert core.recall_at(y, np.arange(10)[::-1].astype(float), 0.1) == 0.5
    assert core.recall_at(y, np.zeros(10), 0.1, 4000) == pytest.approx(0.1, abs=0.02)
