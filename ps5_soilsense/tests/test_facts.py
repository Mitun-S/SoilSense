from soilsense import facts


def _v(m3, m0=0.6, m1=0.2, mbe=0.01, picp=0.8, months=((0.1, 0.6, 0.2),)):
    ab = {k: {"wape_post_install": w, "mbe_pct_post_install": mbe} for k, w in (("M3_full", m3), ("M0_thumb", m0), ("M1_physics", m1))}
    return {"ablation": ab, "intervals_M4": {"picp_p10_p90": picp},
            "monthly": [{"M3_full": a, "M0_thumb": b, "M1_physics": c} for a, b, c in months]}


def _met(v, passed=True):
    return [p["met"] for p in facts._promises(v, {"bayes": {"passed": passed}})]


def test_every_promise_can_be_met():
    assert _met(_v(0.1)) == [True] * 6


def test_misses_are_reported_as_misses():
    assert _met(_v(0.4, mbe=-0.05, picp=0.7, months=((0.4, 0.6, 0.2), (0.1, 0.6, 0.2))), passed=False) == [False] * 6
    assert _met(_v(0.18))[:2] == [True, False]          # halves the thumb rule, not 25% better than physics
    assert _met(_v(0.1, picp=0.86))[4] is False         # ranges that are too wide also miss


def test_a_gain_within_noise_is_not_called_an_improvement():
    f = {"bayes_used": True, "bayes_layer": {"from": 0.088, "to": 0.087, "share": 0.88, "clear": False}}
    assert "does not clearly lower" in facts.bayes_sentence(f)
    f["bayes_layer"].update(share=0.99, clear=True)
    assert "lowers error" in facts.bayes_sentence(f)
    assert "left out" in facts.bayes_sentence({**f, "bayes_used": False})


def test_indian_number_format():
    assert facts.inr(1234567) == "₹12,34,567" and facts.inr(600) == "₹600" and facts.inr(-22000) == "-₹22,000"


def test_second_model_and_dust_wording():
    c = {"adopted": False, "first_wape": 0.09, "second_wape": 0.072, "share_of_resamples_better": 1.0,
         "checks": {"lower_error": True, "coverage": False, "bias": True}}
    assert "its ranges were off target, so by our fixed rule we kept the first" in facts.challenge_sentence({"challenge": c})
    on = {"model": 0.09, "model_dry": None}
    d = {"verdict": "cannot tell", "dry_season_bills": 0, "on_off": {"with": on, "without": on}}
    assert facts.dust_sentence({"deep": {"dust": d}}).startswith("No solar bills")
    assert facts.dust_sentence({"deep": {"dust": {**d, "dry_season_bills": 40}}}).startswith("Only 40")


def _missed(m3=0.4, mbe=-0.05, picp=0.7, months=((0.4, 0.6, 0.2),)):
    v = _v(m3, mbe=mbe, picp=picp, months=months)
    for i, r in enumerate(v["monthly"]):
        r["month"] = 7 + i
    cv = {"bayes": {"passed": False}}
    return {"v": v, "cv": cv, "wape": {k: x["wape_post_install"] for k, x in v["ablation"].items()}, "picp": picp, "promises": facts._promises(v, cv)}


def test_every_miss_is_explained_and_a_met_promise_is_not():
    f = _missed()
    assert len(facts.misses(f)) == sum(not p["met"] for p in f["promises"]) == 6
    text = " ".join(m["gap"] + m["meaning"] for m in facts.misses(f))
    assert "under-estimate by 5.0%" in text and "safer side" in text and "Jul" in text
    ok = _missed(0.1, 0.0, 0.8, ((0.1, 0.6, 0.2),))
    assert [m["gap"] for m in facts.misses(ok)] == ["The sampler did not pass its own checks."]
