"""Synthetic twin of the rooftop_solar_monthly table.

Same columns, types and split layout as the challenge data, built from physics and simple behaviour
models, with the quirks we expect in real billing data (placeholder capacities, bills before the
net meter, missing posting dates, faulty meters, a net-only gross column). Every test, the CI run
and the public demo use this twin; the challenge data is only read on the team's own machines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import physics, schema
from .config import RunPaths, cfg
from .geo import match_town

STRUCTURE = {
    "Electrical Circle - I ,Bhubaneswar": ["BED,BHUBANESWAR", "BCDD-2 ,BHUBANESWAR", "KHED,KHURDA"],
    "Electrical Circle - II ,Bhubaneswar": ["NED , NIMAPARA", "PED,PURI"],
    "Electrical Circle,Cuttack": ["CED,CUTTACK", "CDD-2,CUTTACK", "SED,SALIPUR"],
    "Electrical Circle,Paradeep": ["PDP,PARADEEP", "JED,JAGATSINGHPUR", "KED1,KENDRAPARA"],
    "Electrical Circle,Dhenkanal": ["DED,DHENKANAL", "Angul Division", "TED,TALCHER"],
}
CIRCLE_WEIGHTS = [0.27, 0.12, 0.30, 0.20, 0.11]
SEASON_USE = {1: 0.85, 2: 0.88, 3: 1.0, 4: 1.25, 5: 1.35, 6: 1.25, 7: 1.1, 8: 1.05, 9: 1.05, 10: 1.0, 11: 0.9, 12: 0.85}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_consumers: int | None = None, seed: int | None = None,
             return_consumers: bool = False) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return ({train, val, test}, test_truth) and, if asked, the hidden per-home truth (kWp, k, install)."""
    c = cfg()
    n = int(n_consumers or c["synthetic"]["n_consumers"])
    rng = np.random.default_rng(seed if seed is not None else c["seed"])
    wstart, wend = c["weather"]["start"], c["weather"]["end"]

    circles = list(STRUCTURE)
    circ = rng.choice(len(circles), size=n, p=CIRCLE_WEIGHTS)
    cons = []
    for i in range(n):
        circle = circles[circ[i]]
        division = rng.choice(STRUCTURE[circle])
        sub = f"{division.split(',')[0].strip()[:4]} SD-{rng.integers(1, 5)}"
        cons.append({
            "cons_code": f"FAKE{i:07d}",
            "circle": circle,
            "division": division,
            "sub_division": sub,
            "section": f"{sub} SEC-{rng.integers(1, 6)}",
        })
    con = pd.DataFrame(cons)
    con["town_key"] = [match_town(d, ci, s)[0] for d, ci, s in con[["division", "circle", "sub_division"]].itertuples(index=False)]

    kwp_true = rng.choice([1.0, 2.0, 3.0, 3.3, 4.0, 5.0], size=n, p=[0.30, 0.18, 0.32, 0.10, 0.06, 0.04])
    kwp_true = np.round(kwp_true * rng.uniform(0.97, 1.08, n), 2)
    rec = kwp_true.copy()
    r = rng.random(n)
    rec[r < 0.30] = 0.0                      # missing capacity
    rec[(r >= 0.30) & (r < 0.48)] = 1.0      # placeholder 1.00 regardless of size
    rec[(r >= 0.48) & (r < 0.495)] = kwp_true[(r >= 0.48) & (r < 0.495)] * 1000  # entered in watts
    sanc = np.clip(np.round(kwp_true + rng.choice([-1, 0, 0, 0, 1, 2], n)), 1, None).astype(float)
    con["sol_inst_pack"] = np.round(rec, 2)
    con["sanc_load"] = sanc
    con["bill_load"] = np.clip(sanc + rng.choice([-1, 0, 0, 1], n), 0.5, None)
    con["new_kva_kw_load_md"] = np.round(con["bill_load"] * rng.uniform(1.0, 1.15, n), 2)
    phase = np.where(kwp_true > 4.5, "3Ph", "1Ph")
    con["phase_supply_type"] = phase
    con["volt_lvl"] = np.where(phase == "3Ph", 0.415, 0.23)
    con["ucrate_cat"] = rng.choice(["DOM_OTH", "DOM_OTH", "DOM_OTH", "DOM_OTH", "LT_GENPRPS"], n)
    con["mru"] = [f"MRU{rng.integers(100, 999)}" for _ in range(n)]
    con["portion"] = [f"P{rng.integers(10, 99)}" for _ in range(n)]

    # installation dates: most net meters fitted late April to mid May 2026
    early = pd.Timestamp("2026-04-25") + pd.to_timedelta(rng.integers(0, 21, n), unit="D")
    late = pd.Timestamp("2026-06-01") + pd.to_timedelta(rng.integers(0, 130, n), unit="D")
    net_date = np.where(rng.random(n) < 0.86, early, late)
    con["net_sol_met_date"] = pd.to_datetime(net_date)
    gen = con["net_sol_met_date"] + pd.to_timedelta(rng.integers(-1, 3, n), unit="D")
    gen[rng.random(n) < 0.02] = pd.NaT
    con["gen_sol_met_date"] = gen
    both = rng.random(n) < 0.01                       # both meter dates missing in the master data
    con.loc[both, ["net_sol_met_date", "gen_sol_met_date"]] = pd.NaT
    install_true = pd.to_datetime(net_date)

    k_i = np.clip(rng.normal(0.90, 0.07, n), 0.55, 1.08)            # shading, orientation, true kWp
    base_use = rng.lognormal(np.log(170), 0.55, n)                  # kWh per month
    day_share = np.clip(rng.normal(0.0, 0.6, n), -1.5, 1.5)          # daytime-load tendency
    faulty = rng.random(n) < 0.01                                    # export meter reads 40% high
    # equipment faults (inverter string down, new shade): output drops 35-65% from some month on
    fault_from = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]")
    has_fault = rng.random(n) < 0.04
    fault_from[has_fault] = (install_true[has_fault] + pd.to_timedelta(rng.integers(40, 120, has_fault.sum()), unit="D")).values
    fault_cut = rng.uniform(0.35, 0.65, n)
    bill_day = rng.integers(1, 28, n)

    daily = {t: physics.town_daily(t, wstart, wend) for t in con["town_key"].unique()}

    rows = []
    months = pd.period_range("2025-10", "2026-09", freq="M")
    for i, rowc in con.iterrows():
        d = daily[rowc["town_key"]]
        prev = None
        install = install_true[i]
        for m in months:
            if rng.random() < 0.05:   # bill skipped this month
                continue
            day = int(np.clip(bill_day[i] + rng.integers(-3, 4), 1, 28))
            post = pd.Timestamp(year=m.year, month=m.month, day=day)
            start = prev if prev is not None else post - pd.Timedelta(days=30)
            ndays = max((post - start).days, 1)
            use = base_use[i] * SEASON_USE[m.month] * ndays / 30.0 * rng.lognormal(0, 0.12)
            frac = float(np.clip((post - install).days / ndays, 0, 1))
            g = 0.0
            not_read = False
            if frac > 0:
                win = d.loc[start: post - pd.Timedelta(days=1)]
                g = float(win["ac_soiled"].sum()) * frac * kwp_true[i] * k_i[i] * rng.lognormal(0, 0.05)
                if pd.notna(fault_from[i]) and post > fault_from[i]:
                    g *= 1 - fault_cut[i]
                not_read = rng.random() < 0.03   # generation meter not read this cycle (export still billed)
            if g > 0:
                ratio = np.log(max(use, 1) / g)
                phi = float(np.clip(_sigmoid(-0.3 + 0.9 * ratio + day_share[i]), 0.08, 0.92))
                s = min(phi * g, 0.85 * use)
                e = g - s
                imp = use - s
                if faulty[i]:
                    e *= 1.4
            else:
                e, imp = 0.0, use
            gross = round(max(0.0, imp - e)) if g > 0 else round(imp)
            if not_read:
                g = 0.0
            rows.append({
                **{k: rowc[k] for k in ["cons_code", "circle", "division", "volt_lvl", "sub_division", "section",
                                        "ucrate_cat", "new_kva_kw_load_md", "net_sol_met_date", "gen_sol_met_date",
                                        "phase_supply_type", "bill_load", "sanc_load", "sol_inst_pack", "mru", "portion"]},
                "pstng_date_new": post,
                "tot_sol_gen_units_kwh": round(g, 2),
                "tot_sol_gen_units_kvh": 0.0,
                "tot_imp_units_kwh": round(imp, 2),
                "tot_imp_units_kvh": round(imp * 1.02, 2) if rng.random() < 0.2 else 0.0,
                "tot_exp_units_kwh": round(e, 2),
                "tot_exp_units_kvh": 0.0,
                "gross_cons_units": float(gross),
            })
            prev = post
    df = pd.DataFrame(rows)
    miss = rng.choice(len(df), size=18, replace=False)
    df.loc[miss, "pstng_date_new"] = pd.NaT
    df = schema.coerce(df)

    ids = np.array(df["cons_code"].unique(), dtype=object)
    rng.shuffle(ids)
    a, b = c["synthetic"]["split"][:2]
    n_tr, n_va = int(len(ids) * a), int(len(ids) * b)
    part = {"train": set(ids[:n_tr]), "val": set(ids[n_tr:n_tr + n_va]), "test": set(ids[n_tr + n_va:])}
    out = {s: df[df["cons_code"].isin(v)].reset_index(drop=True) for s, v in part.items()}
    truth = out["test"][["cons_code", "pstng_date_new", *schema.WITHHELD_IN_TEST]].copy()
    out["test"] = out["test"].drop(columns=list(schema.WITHHELD_IN_TEST))
    if return_consumers:
        hidden = pd.DataFrame({"cons_code": con["cons_code"], "kwp_true": kwp_true, "k_true": k_i,
                               "install_true": install_true, "faulty": faulty, "town_key": con["town_key"],
                               "fault_from": fault_from.to_numpy()})
        return out, truth, hidden
    return out, truth


def twin_version() -> str:
    """Changes whenever the generator, its settings or the physics change, so a stale twin is rebuilt."""
    src = Path(__file__).read_bytes()
    blob = src + json.dumps([cfg()["synthetic"], cfg()["seed"], cfg()["weather"]["start"], cfg()["weather"]["end"],
                             physics.physics_tag()]).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def is_current(paths: RunPaths) -> bool:
    f = paths.data_dir / "twin_version.json"
    return f.exists() and json.loads(f.read_text(encoding="utf-8")).get("version") == twin_version()


def write(paths: RunPaths | None = None, n_consumers: int | None = None) -> None:
    paths = paths or RunPaths("synthetic")
    splits, truth, hidden = generate(n_consumers, return_consumers=True)
    table = cfg()["paths"]["table"]
    for s, df in splits.items():
        folder = paths.data_dir / s / table
        folder.mkdir(parents=True, exist_ok=True)
        df.to_parquet(folder / "part-0.parquet", index=False)
    truth.to_parquet(paths.data_dir / "test_truth.parquet", index=False)
    hidden.to_parquet(paths.data_dir / "consumer_truth.parquet", index=False)
    (paths.data_dir / "twin_version.json").write_text(json.dumps({"version": twin_version()}), encoding="utf-8")
    print(f"synthetic twin written to {paths.data_dir}: " + ", ".join(f"{s}={len(d):,}" for s, d in splits.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write the synthetic twin of the challenge table")
    ap.add_argument("--consumers", type=int, default=None)
    write(n_consumers=ap.parse_args().consumers)
