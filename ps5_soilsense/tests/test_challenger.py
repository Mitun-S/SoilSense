"""The adoption rule, the second model's parts, and that no sealed home is ever read."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from soilsense import challenger as ch
from soilsense import deep_checks, features, io, schema, splits
from soilsense.models import SoilSenseModel

QUICK = {"chains": 2, "warmup": 200, "draws": 200, "ess_min": 20}


def _pair(n_home=60, bills=5, first=0.10, second=0.05, width=0.10, bias=0.0):
    rng = np.random.default_rng(1)
    y = rng.uniform(80, 400, n_home * bills)
    z1, z2 = rng.normal(0, 1, (2, len(y)))
    a, b = y * (1 + first * z1), y * (1 + second * z2 + bias)
    return y, a, b, b - width * y, b + width * y, np.repeat(np.arange(n_home), bills)


def test_rule_adopts_a_clear_win_only():
    y, a, b, _, _, h = _pair()
    w = np.quantile(np.abs(y - b) / y, 0.80) * y
    assert ch.decide(y, a, b, b - w, b + w, h)["adopted"]
    assert not ch.decide(y, b, a, a - w * 2, a + w * 2, h)["adopted"]                  # worse model
    assert not ch.decide(y, a, b, b - 5 * w, b + 5 * w, h)["checks"]["coverage"]         # ranges too wide
    y, a, b, lo, hi, h = _pair(first=0.10, second=0.03, bias=0.05)
    r = ch.decide(y, a, b, lo, hi, h)
    assert r["checks"]["lower_error"] and not r["checks"]["bias"] and not r["adopted"]   # over-promises


def test_an_equal_model_is_not_adopted():
    y, a, _, lo, hi, h = _pair()
    assert not ch.decide(y, a, a, lo, hi, h)["adopted"]


def test_blend_finds_the_better_learner_and_weights_are_shares():
    rng = np.random.default_rng(0)
    y = rng.uniform(50, 300, 400)
    w = ch.blend_weights(np.column_stack([y + rng.normal(0, 3, 400), y * 1.5, y * 1.3]), y)
    assert w[0] > 0.95 and w.sum() == pytest.approx(1) and (w >= 0).all()


def test_smoothing_moves_bills_to_the_homes_level():
    g, ppk, home = np.array([80.0, 120.0, 50.0]), np.array([100.0, 100.0, 100.0]), np.array(["a", "a", "b"])
    assert np.allclose(ch.smooth(g, ppk, home, 0.0), g)
    assert np.allclose(ch.smooth(g, ppk, home, 1.0), [100, 100, 50])


def test_home_view_never_uses_generation(cleaned):
    d = features.build(cleaned["train"], features.seasonal_index([cleaned["train"]]))
    changed = d.assign(**{schema.TARGET: 0.0})
    pd.testing.assert_frame_equal(ch.home_view(d)[ch.HOME_VIEW], ch.home_view(changed)[ch.HOME_VIEW])


@pytest.fixture(scope="module")
def first(cleaned):
    d = features.build(cleaned["train"], features.seasonal_index([cleaned["train"]]))
    return SoilSenseModel(n_trials=1, bayes_settings=QUICK).fit(d), d


def test_comparison_resumes_to_the_same_answer(first, tmp_path, monkeypatch):
    m, d = first
    a = ch.compare(d, m, tmp_path, trials=1, bayes_settings=QUICK)
    files = sorted(tmp_path.glob("fold_*.parquet"))
    assert len(files) == 5
    files[2].unlink()                                                        # as if the power went during one fold
    b = ch.compare(d, m, tmp_path, trials=1, bayes_settings=QUICK)
    assert json.dumps(a, default=float) == json.dumps(b, default=float)


def test_second_model_estimates_every_bill_inside_the_limits(first, cleaned):
    m, d = first
    v = ch.SoilSenseV2(m, trials=1, seeds=2).fit(d)
    f = features.build(cleaned["val"], features.seasonal_index([cleaned["train"]]))
    p = v.predict(f)
    on = p["post_gate"].to_numpy()
    assert p[["p10", "p50", "p90", "M3_v1", "consumption_hat"]].notna().all().all()
    assert (p["p10"] <= p["p50"] + 1e-9).all() and (p["p50"] <= p["p90"] + 1e-9).all()
    assert (p["M3_full"].to_numpy()[on] >= f[schema.EXPORT].to_numpy()[on] - 1e-6).all() and (p.loc[~on, "M3_full"] == 0).all()


def test_sealed_and_test_homes_are_never_read(first, cleaned, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(io, "load_split", lambda paths, split: asked.append(split) or (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(io, "load_all", lambda *a, **k: asked.append("all"))
    monkeypatch.setattr(ch.audit, "load_flags", lambda p: {"install_lag_days": 0})
    with pytest.raises(RuntimeError):
        ch.load_train(None)

    class P:
        artifacts = reports = tmp_path
    joblib.dump(first[0], tmp_path / "model.joblib")
    (tmp_path / "challenge.json").write_text('{"adopted": false, "stamp": "x"}')
    with pytest.raises(RuntimeError):
        deep_checks.run(P)
    assert set(asked) == {"train"}


def test_a_division_is_scored_by_a_model_that_never_saw_it(first):
    m, d = first
    k = d["division"].astype(str).mode()[0]
    out = deep_checks.fit_predict(m, None, d[d["division"].astype(str) != k], d[d["division"].astype(str) == k], QUICK)
    assert set(out["division"]) == {k} and out["g"].notna().all()


def test_rupee_error_is_zero_for_a_perfect_estimate():
    o = pd.DataFrame({"imp": [100.0, 60.0], "exp": [80.0, 200.0], "y": [200.0, 260.0]})
    o["perfect"], o["physics"], o["thumb"] = o["y"], o["y"] * 0.8, o["y"] * 1.5
    r = deep_checks.rupees(o, "perfect")
    assert r["model"]["mean_abs"] == 0 and r["thumb"]["total_bias"] > 0 > r["physics"]["total_bias"]


def test_outer_folds_keep_homes_whole(first):
    d = first[1]
    f = splits.consumer_folds(d, 5, 2038)
    assert d.groupby(schema.ID).apply(lambda g: len(set(f[d.index.get_indexer(g.index)])), include_groups=False).max() == 1
