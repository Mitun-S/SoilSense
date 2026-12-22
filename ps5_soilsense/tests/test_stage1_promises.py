"""Promises from the Stage 1 deck that no other test covers. Public rules and weather only, no bill data."""
import sys
from pathlib import Path

import numpy as np
import pytest

from soilsense import advisor
from soilsense import economics as eco
from soilsense.config import tariff

APP = Path(__file__).parents[1] / "app"


def _price_unit_by_unit(units: int) -> float:
    """A second, deliberately simple bill: price every unit on its own slab."""
    slabs = tariff()["energy_slabs"]["slabs"]
    return sum(next(s["rate"] for s in slabs if s["upto"] is None or u <= s["upto"]) for u in range(1, units + 1))


@pytest.mark.parametrize("units", [1, 49, 50, 51, 99, 120, 150, 199, 200, 201, 250, 299, 333, 399, 400, 401, 512, 640, 999, 2500])
def test_twenty_sample_bills_match_to_one_rupee(units):
    # the released data has no rupee amounts, so these are sample bills, not real ones
    assert eco.energy_charge(units) == pytest.approx(_price_unit_by_unit(units), abs=1)


def test_calculator_gives_the_stage_1_answer():
    a = advisor.advise("bhubaneswar", 250)
    s = a["sizes"][2]
    assert a["recommended_kw"] == 2                                    # "2 kW, not 3 kW"
    assert s["savings_inr"]["p50"] == pytest.approx(12350, rel=0.05)   # "₹12,350 a year"
    assert 12 * s["payback_years"]["p50"] == pytest.approx(10, abs=1)  # "about 10 months"
    assert a["sizes"][3]["net_cost"] - s["net_cost"] == 22000          # "pay ₹22,000 less"


def test_advice_never_exceeds_the_roof_and_ranges_stay_ordered():
    for town in ("bhubaneswar", "puri", "angul"):
        for units in (30, 150, 400, 900):
            for roof in (100, 250, 2000):
                a = advisor.advise(town, units, None, roof)
                assert 1 <= a["recommended_kw"] <= roof / advisor.SQFT_PER_KW, (town, units, roof)
                for s in a["sizes"].values():
                    g = s["generation_kwh"]
                    assert g["p10"] <= g["p50"] <= g["p90"]
                    assert np.isfinite(s["savings_inr"]["p50"])


@pytest.mark.parametrize("web_host", [False, True])
def test_take_away_summary_is_a_pdf(monkeypatch, tmp_path, web_host):
    """The web host is Linux with only requirements-app.txt: no Windows fonts and no matplotlib."""
    from soilsense import pdf_fonts
    if web_host:
        monkeypatch.setattr(pdf_fonts, "WINDOWS", tmp_path)
        monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.syspath_prepend(str(APP))
    sys.modules.pop("summary_pdf", None)
    import summary_pdf
    assert bytes(summary_pdf.build(advisor.advise("bhubaneswar", 250, None, 500), 500)).startswith(b"%PDF")
