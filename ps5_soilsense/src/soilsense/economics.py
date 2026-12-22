"""Tariff, net metering, subsidy, payback, right-sizing and cleaning advice (S8, report §11-12)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import soiling
from .config import tariff

DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
STANDARD_SIZES = [1, 2, 3, 4, 5, 6, 8, 10]
Z90 = 1.2816


def energy_charge(units: float) -> float:
    """LT domestic slab energy charge in ₹ for one month's billed units (fixed charge and duty excluded)."""
    units = max(0.0, float(units))
    cost, lower = 0.0, 0.0
    for s in tariff()["energy_slabs"]["slabs"]:
        upper = float("inf") if s["upto"] is None else float(s["upto"])
        if units > lower:
            cost += (min(units, upper) - lower) * s["rate"]
        lower = upper
    return cost


def units_from_energy_charge(rupees: float) -> float:
    """Inverse of energy_charge: the monthly units behind the energy-charge line of a bill."""
    left, units, lower = max(0.0, float(rupees)), 0.0, 0.0
    for s in tariff()["energy_slabs"]["slabs"]:
        width = float("inf") if s["upto"] is None else float(s["upto"]) - lower
        step = min(width, left / s["rate"])
        units, left = units + step, left - step * s["rate"]
        if step < width:
            break
        lower = float(s["upto"])
    return units


def marginal_rate(units: float) -> float:
    for s in tariff()["energy_slabs"]["slabs"]:
        upper = float("inf") if s["upto"] is None else float(s["upto"])
        if units <= upper:
            return float(s["rate"])
    return float(tariff()["energy_slabs"]["slabs"][-1]["rate"])


@dataclass
class YearResult:
    bill_without: float
    bill_with: float
    savings: float
    credited_kwh: float
    unpaid_kwh: float
    monthly_savings: list[float] = field(default_factory=list)


def net_metering_year(use_kwh: np.ndarray, gen_kwh: np.ndarray, method: str | None = None) -> YearResult:
    """One settlement year under the OERC SOP (2023): credited solar is capped at 90% of the year's
    consumption and surplus left at settlement earns ₹0.

    method="yearly" (default, as the SOP settles): credited = min(yearly generation, 0.9 x yearly use); the
    units still to pay are spread over the months in proportion to use and billed on the slabs.
    method="monthly": bill-by-bill netting with surplus banked to later months, credit stopped once the cap
    is reached. It shows how bills look month to month; kept as a sensitivity.
    """
    nm = tariff()["net_metering"]
    method = method or nm.get("method", "yearly")
    use = np.asarray(use_kwh, float)
    gen = np.asarray(gen_kwh, float)
    total_use = float(use.sum())
    cap = nm["credit_cap_share_of_annual_consumption"] * total_use
    if method == "yearly":
        credited = min(float(gen.sum()), cap)
        share = credited / total_use if total_use > 0 else 0.0
        b0 = np.array([energy_charge(c) for c in use])
        b1 = np.array([energy_charge(c * (1 - share)) for c in use])
        monthly = list(b0 - b1)
        unpaid = float(gen.sum()) - credited
        return YearResult(float(b0.sum()), float(b1.sum()), float((b0 - b1).sum()), credited, max(0.0, unpaid),
                          monthly)
    if method != "monthly":
        raise ValueError(f"method must be 'yearly' or 'monthly', got {method!r}")
    bank, credited, with_bill, without_bill, monthly = 0.0, 0.0, 0.0, 0.0, []
    for c, g in zip(use, gen):
        available = g + bank
        offset = min(c, available, max(0.0, cap - credited))
        credited += offset
        bank = available - offset
        b0, b1 = energy_charge(c), energy_charge(c - offset)
        without_bill += b0
        with_bill += b1
        monthly.append(b0 - b1)
    unpaid = float(gen.sum()) - credited
    return YearResult(without_bill, with_bill, without_bill - with_bill, credited, max(0.0, unpaid), monthly)


def subsidy(kwp: float, state: bool = True) -> float:
    """Central subsidy plus the Odisha top-up; state=False shows the cost without the top-up (funded to March 2027)."""
    total = 0.0
    for key in ("central", "state"):
        s = tariff()["subsidy"][key]
        if key == "state" and not (state and s.get("enabled", True)):
            continue
        k = min(kwp, s["max_kw"])
        total += min(k, 2) * s["per_kw_first_2kw"] + max(0.0, k - 2) * s["third_kw"]
    return total


def installed_cost(kwp: float) -> float:
    ic = tariff()["installed_cost"]
    table = {int(k): float(v) for k, v in ic["by_kw"].items()}
    if kwp <= 5:
        ks = sorted(table)
        return float(np.interp(kwp, ks, [table[k] for k in ks]))
    return table[5] + (kwp - 5) * ic["per_kw_above_5"]


def net_cost(kwp: float, state: bool = True) -> float:
    return max(0.0, installed_cost(kwp) - subsidy(kwp, state))


def payback_years(net: float, annual_savings: float, escalation: float = 0.0, discount: float = 0.0,
                  kwp: float = 0.0, horizon: int | None = None) -> float:
    """Smallest n with cumulative (degraded, escalated, discounted) savings >= net cost (+ inverter at year 12)."""
    f = tariff()["finance"]
    horizon = horizon or f["horizon_years"]
    if annual_savings <= 0:
        return float("inf")
    d = f["degradation_per_year"]
    inv_year = tariff()["installed_cost"]["inverter_replacement_year"]
    inv_cost = tariff()["installed_cost"]["inverter_replacement_per_kw"] * kwp
    cum, target = 0.0, net
    for n in range(1, horizon + 1):
        s = annual_savings * (1 - d) ** (n - 1) * (1 + escalation) ** (n - 1) / (1 + discount) ** n
        if n == inv_year:
            target += inv_cost / (1 + discount) ** n
        if cum + s >= target:
            return n - 1 + (target - cum) / s
        cum += s
    return float("inf")


def recommended_size(annual_use_kwh: float, yield_kwh_per_kwp: float) -> int:
    """Biggest standard size whose generation still earns: about 0.9 x yearly units / local yield."""
    if yield_kwh_per_kwp <= 0:
        return 1
    x = 0.9 * annual_use_kwh / yield_kwh_per_kwp
    fits = [s for s in STANDARD_SIZES if s <= x + 0.15]
    return int(fits[-1]) if fits else 1


def best_value_size(monthly_use: np.ndarray, gen_per_kwp: np.ndarray, max_kw: float = 10, state_subsidy: bool = True,
                    years: int = 10) -> int:
    """The size that leaves the family with the most money after `years` (savings minus net cost).

    recommended_size answers "how much solar can this home use?". The two differ for small users: after subsidy
    2 kW costs less than 1 kW, so it is the better buy even though part of its output earns nothing.
    Ten years ends before the inverter is replaced. Ties go to the smaller system."""
    use, gen = np.asarray(monthly_use, float), np.asarray(gen_per_kwp, float)
    sizes = [s for s in STANDARD_SIZES if s <= max_kw]
    if not sizes:
        return 0
    return int(max(sizes, key=lambda k: (round(years * net_metering_year(use, gen * k).savings - net_cost(k, state_subsidy)), -k)))


def household_plan(monthly_use: np.ndarray, gen_per_kwp_p50: np.ndarray, gen_per_kwp_p10: np.ndarray,
                   gen_per_kwp_p90: np.ndarray, sigma_home: float = 0.12, sizes=(1, 2, 3, 4, 5),
                   state_subsidy: bool = True) -> dict:
    """Everything the calculator shows for one home: per size, generation, savings and payback as P10/P50/P90."""
    use = np.asarray(monthly_use, float)
    spread = np.exp(Z90 * sigma_home)
    yield50 = float(np.sum(gen_per_kwp_p50))
    rec = recommended_size(float(use.sum()), yield50)
    out = {"recommended_kw": rec, "annual_use_kwh": round(float(use.sum()), 1), "yield_p50_kwh_per_kwp": round(yield50, 1),
           "sizes": {}}
    for k in sizes:
        res = {}
        for q, prof, mult in (("p10", gen_per_kwp_p10, 1 / spread), ("p50", gen_per_kwp_p50, 1.0), ("p90", gen_per_kwp_p90, spread)):
            yr = net_metering_year(use, np.asarray(prof, float) * k * mult)
            res[q] = yr
        nc = net_cost(k, state_subsidy)
        out["sizes"][k] = {
            "generation_kwh": {q: round(float(np.sum(p)) * k * m, 0) for q, p, m in
                               (("p10", gen_per_kwp_p10, 1 / spread), ("p50", gen_per_kwp_p50, 1.0), ("p90", gen_per_kwp_p90, spread))},
            "monthly_generation_p10": [round(float(v) * k / spread, 1) for v in gen_per_kwp_p10],
            "monthly_generation_p50": [round(float(v) * k, 1) for v in gen_per_kwp_p50],
            "monthly_generation_p90": [round(float(v) * k * spread, 1) for v in gen_per_kwp_p90],
            "savings_inr": {q: round(r.savings, 0) for q, r in res.items()},
            "monthly_savings_p50": [round(v, 0) for v in res["p50"].monthly_savings],
            "unpaid_kwh_p50": round(res["p50"].unpaid_kwh, 0),
            "installed_cost": round(installed_cost(k), 0),
            "subsidy": round(subsidy(k, state_subsidy), 0),
            "net_cost": round(nc, 0),
            "payback_years": {q: round(payback_years(nc, r.savings, kwp=k), 2) for q, r in res.items()},
            "simple_payback_years": round(nc / res["p50"].savings, 2) if res["p50"].savings > 0 else None,
        }
    return out


def cleaning_advice(kwp: float, daily_kwh_per_kwp: float, monthly_units: float, soil_rate: float, month: int,
                    credited: bool = True) -> dict:
    """Report §12: clean every T* = sqrt(2c / (r v)) days, never in the monsoon, never when the 90% cap binds."""
    c = tariff()["cleaning"]
    if month in c["monsoon_months"]:
        return {"advice": "No cleaning needed: monsoon rain keeps panels clean.", "diy_days": None, "hired_days": None}
    if not credited:
        return {"advice": "Extra units would earn ₹0 under the 90% cap, so cleaning does not pay.", "diy_days": None,
                "hired_days": None}
    v = kwp * daily_kwh_per_kwp * marginal_rate(monthly_units)
    diy = soiling.cleaning_interval_days(c["diy_cost"], soil_rate, v)
    hired = soiling.cleaning_interval_days(c["hired_cost"], soil_rate, v)
    return {"advice": f"Clean every {diy:.0f} days yourself, or every {hired:.0f} days if you hire someone.",
            "diy_days": round(diy, 0), "hired_days": round(hired, 0), "value_inr_per_day": round(v, 1)}
