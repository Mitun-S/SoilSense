import pytest

from soilsense import advisor
from soilsense import economics as eco


@pytest.mark.parametrize("units", [10, 50, 120, 250, 400, 733])
def test_units_from_a_bill_undo_the_bill(units):
    assert eco.units_from_energy_charge(eco.energy_charge(units)) == pytest.approx(units)


def test_250_unit_home_gets_two_kw():
    a = advisor.advise("bhubaneswar", 250)
    assert a["recommended_kw"] == 2 and not a["calibrated"] and set(a["sizes"]) == {1, 2, 3}


def test_small_roof_limits_the_size():
    a = advisor.advise("bhubaneswar", 400, roof_sqft=150)
    assert a["best_kw"] == 3 and a["recommended_kw"] == 1 and a["roof_limits"]
    assert advisor.advise("bhubaneswar", 400, roof_sqft=60)["recommended_kw"] == 0


def test_local_level_scales_output():
    bayes = {"mu_div": {"BED,BHUBANESWAR": 0.8, "CED,CUTTACK": 0.9, "PED,PURI": 1.0}, "sigma_k": 0.15}
    base, local = advisor.advise("bhubaneswar", 250), advisor.advise("bhubaneswar", 250, bayes)
    assert local["yield_p50_kwh_per_kwp"] == pytest.approx(0.8 * base["yield_p50_kwh_per_kwp"], rel=1e-3)
    assert advisor.advise("angul", 250, bayes)["level"] == pytest.approx(0.9)      # no Angul level: the middle one


def test_state_top_up_can_be_switched_off():
    a = advisor.advise("bhubaneswar", 250, state_subsidy=False)
    assert a["sizes"][3]["net_cost"] == 92000


def test_no_cleaning_advice_in_the_monsoon():
    a = advisor.advise("bhubaneswar", 250)
    assert advisor.cleaning(a, 7)["diy_days"] is None and advisor.cleaning(a, 1)["diy_days"] > 0
