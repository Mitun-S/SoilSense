"""Simulated records with the released columns, to develop and test on. Nothing here comes from the challenge rows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GOOD = ["routine inspection done", "silica gel changed", "periodic maintenance", "earthing checked ok", "cleaning and tightening"]
BAD = ["oil leak at tank", "lt fuse blown again", "terminal sparking", "overload one phase", "hot smell near bushing", "neutral loose"]


def write(folder: Path, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    n = 1151
    feeders = [f"11KV FEEDER {chr(65 + i % 26)}{i:02d}" for i in range(60)]
    master = pd.DataFrame({"dt_id": [f"DT{i:05d}" for i in range(n)], "dt_loading_key": [f"LK{i:05d}" for i in range(n)],
                           "dt_name": [f"{w} SAHI {i}" for i, w in enumerate(rng.choice(["PATIA", "NAYAPALLI", "CHANDAKA", "BARAMUNDA", "JATNI", "KHANDAGIRI"], n))],
                           "feeder_name": rng.choice(feeders, n), "rating_kva": rng.choice([25, 63, 100, 250, 500], n)})
    peak = rng.lognormal(-0.35, 0.4, n)
    load = []
    for i in rng.permutation(n)[:1029]:
        for slot in ("evening", "night"):
            f = peak[i] * (1 if slot == "evening" else 0.8)
            load.append(dict(month_year=pd.Timestamp("2026-05-01"), analysis_date=pd.Timestamp("2026-06-01"), dt_loading_key=master.dt_loading_key[i], dt_name=master.dt_name[i],
                             dt_capacity_kva=int(master.rating_kva[i]), peak_kva_avg_8_slots=f * master.rating_kva[i], loading_fraction=f, time_slot=slot, persistent_loading_band="x"))
    units = rng.permutation(n)[:560]
    frail = rng.gamma(1.0, 1.0, len(units)) * (0.5 + peak[units] ** 2)
    rows = []
    for u, fr in zip(units, frail):
        for _ in range(1 + rng.poisson(0.7 + 0.3 * fr)):
            bad = rng.random() < min(0.75, 0.12 + 0.12 * fr)
            broke = bad and rng.random() < 0.18
            t = pd.Timestamp("2025-04-01") + pd.Timedelta(hours=float(rng.uniform(0, 548 * 24)))
            rows.append(dict(dt_maint_id=f"M-{9000 + u}", notification_type="Breakdown" if broke else ("Corrective" if bad else "Preventive"), notif_date=t, malfunct_start=t,
                             malfunct_end=t + pd.Timedelta(hours=float(rng.uniform(1, 40))), notification_text=str(rng.choice(BAD if bad else GOOD)),
                             functional_location_text=f"{master.dt_name[u]} {master.feeder_name[u]}" if rng.random() < 0.8 else "SUBSTATION", equipment_text="DT", parts_serviced="fuse" if bad else None))
    d = pd.DataFrame(rows)
    for col in ("dt_maint_id", "functional_location_text", "equipment_text", "notification_text", "malfunct_start", "malfunct_end"):
        d.loc[rng.random(len(d)) < 0.03, col] = None            # gaps, as real records have
    for name, lo, hi in (("train", "2025-01-01", "2026-04-01"), ("val", "2026-04-01", "2026-06-01")):
        (folder / name).mkdir(parents=True, exist_ok=True)
        d[(d.notif_date >= lo) & (d.notif_date < hi)].reset_index(drop=True).to_parquet(folder / name / "maintenance_notifications.parquet")
    late = d[d.notif_date >= "2026-06-01"].dt_maint_id.dropna().unique()
    for sub in ("test", "reference"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"dt_maint_id": late, "window_start": pd.Timestamp("2026-06-01").date(), "window_end": pd.Timestamp("2026-09-30").date()}).to_parquet(folder / "test" / "prediction_candidates.parquet")
    master.to_parquet(folder / "reference" / "dt_master.parquet")
    pd.DataFrame(load).to_parquet(folder / "reference" / "dt_peak_loading_2026_05.parquet")
    return folder
