"""A small but complete fit: gate, Bayesian layer (short chains), boosting, conformal bands."""
import numpy as np
import pytest

from soilsense import features, schema
from soilsense.models import SoilSenseModel, wape


@pytest.fixture(scope="module")
def fitted(cleaned):
    season = features.seasonal_index(list(cleaned.values()))
    f = {s: features.build(d, season) for s, d in cleaned.items()}
    m = SoilSenseModel(n_trials=2, bayes_settings={"chains": 2, "warmup": 300, "draws": 300, "ess_min": 100})
    m.fit(f["train"])
    return m, f


def test_bayes_layer_converges_and_is_used(fitted):
    m, _ = fitted
    diag = m.bayes.diagnostics
    assert diag["level_model"]["divergences"] == 0
    assert diag["level_model"]["rhat_max"] < 1.05
    assert 0.6 < diag["level_model"]["posterior_predictive_80pct_coverage"] < 0.95
    assert all(0.5 < v < 1.3 for v in m.bayes.mu_div.values())


def test_predictions_are_physical(fitted):
    m, f = fitted
    p = m.predict(f["val"])
    e = f["val"][schema.EXPORT].to_numpy()
    post = p["post_gate"].to_numpy()
    assert (p.loc[post, "M3_full"].to_numpy() + 1e-9 >= e[post]).all()        # never below export
    assert (p["p10"] <= p["p50"] + 1e-9).all() and (p["p50"] <= p["p90"] + 1e-9).all()
    assert (p.loc[~post, "M3_full"] == 0).all()
    assert p[["M3_full", "p10", "p90"]].notna().all().all()


def test_model_beats_the_thumb_rule_and_bands_cover(fitted):
    m, f = fitted
    p = m.predict(f["val"])
    y = f["val"][schema.TARGET].to_numpy()
    post = y > 0
    assert wape(y[post], p["M3_full"][post]) < 0.5 * wape(y[post], p["M0_thumb"][post])
    cover = np.mean((y[post] >= p["p10"][post]) & (y[post] <= p["p90"][post]))
    assert 0.6 < cover < 0.97                       # small twin: wide tolerance around 80%


def test_ladder_variants_exist(fitted):
    m, f = fitted
    p = m.predict(f["val"])
    for name in ("M2_boost_bills_only", "M2b_plus_baseline", "M2c_plus_physics", "A_full_minus_baseline"):
        assert name in p.columns
    assert m.cv_report["cqr"]["coverage_after"] == pytest.approx(0.8, abs=0.05)


def test_fit_is_deterministic(cleaned, fitted):
    m, f = fitted
    season = features.seasonal_index(list(cleaned.values()))
    f2 = {s: features.build(d, season) for s, d in cleaned.items()}
    m2 = SoilSenseModel(n_trials=2, bayes_settings={"chains": 2, "warmup": 300, "draws": 300, "ess_min": 100})
    m2.fit(f2["train"])
    a, b = m.predict(f["val"]), m2.predict(f2["val"])
    assert np.allclose(a["M3_full"], b["M3_full"]) and np.allclose(a["p90"], b["p90"])


def test_failed_bayes_checks_drop_the_layer_and_the_run_still_finishes(cleaned):
    """If the sampler does not converge, its outputs leave the model and every estimate is still produced."""
    season = features.seasonal_index(list(cleaned.values()))
    f = {s: features.build(d, season) for s, d in cleaned.items()}
    m = SoilSenseModel(n_trials=1, bayes_settings={"chains": 2, "warmup": 100, "draws": 100, "ess_min": 1e9})
    m.fit(f["train"])
    assert m.bayes.diagnostics["passed"] is False
    assert m.bayes_used is False and m.cv_report["bayes_used_in_model"] is False
    assert not set(features.GROUPS["bayes"]) & set(m.cols_full)
    p = m.predict(f["val"])
    assert p[["M3_full", "M3a_bayes_inversion", "p10", "p90"]].notna().all().all()
