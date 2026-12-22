import numpy as np
import pandas as pd
import pytest

from soilsense import evaluate
from soilsense.models import physics_bounds, wape


def test_wape_and_pinball_by_hand():
    y, p = np.array([100.0, 200.0, 0.0]), np.array([110.0, 180.0, 5.0])
    assert wape(y, p) == pytest.approx(35 / 300)
    assert evaluate.pinball(np.array([10.0]), np.array([8.0]), 0.9) == pytest.approx(0.9 * 2)
    assert evaluate.pinball(np.array([10.0]), np.array([12.0]), 0.9) == pytest.approx(0.1 * 2)


def test_interval_metrics():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    m = evaluate.interval_metrics(y, y - 5, y, y + 5)
    assert m["picp_p10_p90"] == 1.0 and m["mpiw_kwh"] == 10.0
    m2 = evaluate.interval_metrics(y, y + 1, y + 2, y + 3)
    assert m2["picp_p10_p90"] == 0.0


def test_physics_bounds_floor_and_ceiling():
    d = pd.DataFrame({"tot_exp_units_kwh": [50.0, 10.0, 0.0], "clear_post": [100.0, 100.0, 0.0],
                      "kwp_clean": [1.0, 2.0, 3.0]})
    out = physics_bounds(d, np.array([20.0, 500.0, 7.0]))
    assert out[0] == 50.0                  # never below export
    assert out[1] == pytest.approx(220.0)  # never above 1.1 x clear-sky x kWp
    assert out[2] == 0.0                   # no sun in the window (before install): nothing


def test_point_metrics_use_post_install_rows():
    y = np.array([0.0, 100.0, 100.0])
    p = np.array([30.0, 110.0, 90.0])
    m = evaluate.point_metrics(y, p, y > 0)
    assert m["wape_post_install"] == pytest.approx(0.1)
    assert m["mbe_pct_post_install"] == pytest.approx(0.0)


def test_bootstrap_resamples_whole_homes():
    rng = np.random.default_rng(0)
    rows = []
    for h in range(40):
        for _ in range(4):
            y = 100 + rng.normal(0, 5)
            rows.append({"cons_code": f"H{h}", "_y": y, "_post": True, "M3_full": y * 1.05, "M1_physics": y * 1.3,
                         "p10": y * 0.9, "p90": y * 1.1})
    out = evaluate.bootstrap(pd.DataFrame(rows), ["M3_full", "M1_physics"], n_boot=200)
    assert out["homes"] == 40
    lo, hi = out["wape_ci90"]["M3_full"]
    assert lo <= 0.05 <= hi
    assert out["m3_better_than"]["M1_physics"]["share_of_resamples"] == 1.0
