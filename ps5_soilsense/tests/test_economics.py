"""The savings engine reproduces the Stage 1 report §11 table and the business case on slide 12."""
import numpy as np
import pytest

from soilsense import business
from soilsense import economics as eco
from soilsense.config import tariff

DAYS = eco.DAYS
# report §3.1: Bhubaneswar clean P50, kWh/kWp/day; the §11 table scales it to 1,281 kWh/kWp/yr
P50_DAY = np.array([3.34, 4.18, 4.09, 4.20, 4.06, 3.32, 2.88, 2.74, 3.11, 3.66, 3.56, 3.21])
PROFILE = P50_DAY * DAYS * 1281 / float(np.sum(P50_DAY * DAYS))

# monthly units -> {kW: (₹ savings a year, simple payback years, unpaid kWh)}
REPORT_11 = {
    150: {1: (5875, 2.6, 0), 2: (6858, 1.5, 942), 3: (6858, 4.7, 2223)},
    250: {1: (6621, 2.3, 0), 2: (12350, 0.8, 0), 3: (12750, 2.5, 1143)},
    400: {1: (7302, 2.1, 0), 2: (14441, 0.7, 0), 3: (20462, 1.6, 0)},
}


def test_slab_bill_by_hand():
    assert eco.energy_charge(0) == 0
    assert eco.energy_charge(50) == pytest.approx(145.0)
    assert eco.energy_charge(250) == pytest.approx(50 * 2.9 + 150 * 4.7 + 50 * 5.7)
    assert eco.energy_charge(500) == pytest.approx(50 * 2.9 + 150 * 4.7 + 200 * 5.7 + 100 * 6.1)
    assert eco.marginal_rate(120) == 4.70 and eco.marginal_rate(450) == 6.10


def test_net_costs_after_both_subsidies():
    assert [eco.net_cost(k) for k in (1, 2, 3)] == [15000, 10000, 32000]


@pytest.mark.parametrize("units", sorted(REPORT_11))
@pytest.mark.parametrize("kw", [1, 2, 3])
def test_report_table_11(units, kw):
    savings, payback, unpaid = REPORT_11[units][kw]
    yr = eco.net_metering_year(np.full(12, units, float), PROFILE * kw)
    assert yr.savings == pytest.approx(savings, abs=1)
    assert yr.unpaid_kwh == pytest.approx(unpaid, abs=1)
    assert eco.net_cost(kw) / yr.savings == pytest.approx(payback, abs=0.05)
    # the full payback formula (degradation, no discount, inverter at year 12) rounds to the same figure
    assert round(eco.payback_years(eco.net_cost(kw), yr.savings, kwp=kw), 1) == pytest.approx(payback, abs=0.051)


def test_without_state_top_up(monkeypatch):
    t = tariff()
    monkeypatch.setitem(t["subsidy"]["state"], "enabled", False)
    assert eco.net_cost(3) == 92000
    yr = eco.net_metering_year(np.full(12, 250.0), PROFILE * 3)
    assert eco.net_cost(3) / yr.savings == pytest.approx(7.2, abs=0.05)


def test_ninety_percent_cap_and_zero_surplus():
    use = np.full(12, 150.0)
    big = eco.net_metering_year(use, PROFILE * 5)
    assert big.credited_kwh == pytest.approx(0.9 * 1800)
    assert big.unpaid_kwh == pytest.approx(PROFILE.sum() * 5 - 1620)
    # a larger system never saves more once the cap binds
    assert eco.net_metering_year(use, PROFILE * 3).savings == pytest.approx(big.savings)


def test_monthly_method_is_a_close_sensitivity():
    use = np.full(12, 250.0)
    y = eco.net_metering_year(use, PROFILE * 2, method="yearly").savings
    m = eco.net_metering_year(use, PROFILE * 2, method="monthly").savings
    assert m <= y + 1 and abs(m - y) / y < 0.05
    with pytest.raises(ValueError):
        eco.net_metering_year(use, PROFILE, method="weekly")


def test_right_size_is_two_kw_for_a_250_unit_home():
    assert eco.recommended_size(3000, 1281) == 2
    assert eco.recommended_size(1800, 1281) == 1
    assert eco.recommended_size(4800, 1281) == 3


def test_household_plan_ranges_are_ordered():
    plan = eco.household_plan(np.full(12, 250.0), PROFILE, PROFILE * 0.93, PROFILE * 1.05)
    assert plan["recommended_kw"] == 2
    for v in plan["sizes"].values():
        g, s = v["generation_kwh"], v["savings_inr"]
        assert g["p10"] <= g["p50"] <= g["p90"]
        assert s["p10"] <= s["p50"] <= s["p90"]
        assert v["payback_years"]["p90"] <= v["payback_years"]["p10"]


def test_cleaning_advice_rules():
    assert eco.cleaning_advice(3, 4.0, 250, 0.003, month=7)["diy_days"] is None          # monsoon
    assert eco.cleaning_advice(3, 4.0, 250, 0.003, month=1, credited=False)["diy_days"] is None
    a = eco.cleaning_advice(3, 4.0, 250, 0.003, month=1)
    assert a["diy_days"] < a["hired_days"]
    v = 3 * 4.0 * 5.70
    assert a["diy_days"] == pytest.approx(round(np.sqrt(2 * 20 / (0.003 * v))), abs=1)


def test_business_case_slide_12():
    base = business.case("base")
    assert base["roi_3yr"] == pytest.approx(0.85, abs=0.005)
    assert base["irr"] == pytest.approx(1.22, abs=0.01)
    assert round(base["payback_months"]) == 18
    assert business.case("late")["roi_3yr"] < base["roi_3yr"]
    assert business.case("two_only")["roi_3yr"] < 0


def test_impact_numbers():
    imp = business.impact()
    assert imp["money"]["value_inr_crore"] == 22.0
    assert imp["energy"]["value_mwh"] == pytest.approx(12810)
    assert imp["time"]["value_hours_per_week"] == pytest.approx(25.6)
