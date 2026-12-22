"""IEC 60076-7 hot-spot temperature and insulation ageing for oil-filled distribution transformers.

Difference equations with a two-minute step. The load of each unit is one number (its May 2026 peak against
its rating); a documented evening-peak shape turns it into a day. Checked against the standard's own points.
"""
from __future__ import annotations

import numpy as np

P = dict(d_or=55.0, h_r=23.0, R=5.0, x=0.8, y=1.6, k11=1.0, k21=1.0, k22=2.0, tau_o=180.0, tau_w=4.0, dt=2.0)


def steady_hot_spot(K, ambient):
    K = np.asarray(K, float)
    return ambient + P["d_or"] * ((1 + K ** 2 * P["R"]) / (1 + P["R"])) ** P["x"] + P["h_r"] * K ** P["y"]


def ageing_rate(hot_spot):
    """Relative ageing V: 1 at 98 C, doubling every 6 C (paper that is not thermally upgraded)."""
    return 2.0 ** ((np.asarray(hot_spot, float) - 98.0) / 6.0)


def simulate(load: np.ndarray, ambient: np.ndarray) -> np.ndarray:
    """load: steps x units (per unit of rating), ambient: steps. Returns the hot-spot temperature per step and unit."""
    load = np.atleast_2d(np.asarray(load, float).T).T
    o = ambient[0] + P["d_or"] * ((1 + load[0] ** 2 * P["R"]) / (1 + P["R"])) ** P["x"]
    h1, h2 = P["k21"] * P["h_r"] * load[0] ** P["y"], (P["k21"] - 1) * P["h_r"] * load[0] ** P["y"]
    a_o, a1, a2 = P["dt"] / (P["k11"] * P["tau_o"]), P["dt"] / (P["k22"] * P["tau_w"]), P["dt"] * P["k22"] / P["tau_o"]
    out = np.empty_like(load)
    for t in range(len(load)):
        K = load[t]
        o = o + a_o * (P["d_or"] * ((1 + K ** 2 * P["R"]) / (1 + P["R"])) ** P["x"] - (o - ambient[t]))
        rise = P["h_r"] * K ** P["y"]
        h1 = h1 + a1 * (P["k21"] * rise - h1)
        h2 = h2 + a2 * ((P["k21"] - 1) * rise - h2)
        out[t] = o + h1 - h2
    return out


def day_shapes(n: int, seed: int) -> list[dict]:
    """Evening-peak day shapes: load factor 0.45-0.65, peak between 18:00 and 21:00."""
    rng = np.random.default_rng(seed)
    return [dict(load_factor=float(rng.uniform(0.45, 0.65)), peak=float(rng.uniform(18, 21))) for _ in range(n)]


def load_profile(ambient_hourly: np.ndarray, shape: dict) -> np.ndarray:
    """Hourly load relative to its own 99th percentile; hotter hours add cooling load above 26 C."""
    h = np.arange(len(ambient_hourly)) % 24
    away = np.minimum(np.abs(h - shape["peak"]), 24 - np.abs(h - shape["peak"]))
    bump = np.exp(-0.5 * (away / 2.5) ** 2)
    m, f = bump.mean(), shape["load_factor"]
    base = np.clip((f - m) / (1 - m), 0.05, 0.95)                      # so the day averages to the load factor
    s = (base + (1 - base) * bump) * (1 + 0.01 * np.clip(ambient_hourly - 26, 0, None))
    return s / np.quantile(s, 0.99)


def window_table(ambient_hourly: np.ndarray, peaks: np.ndarray, shapes: list[dict]) -> dict:
    """For a grid of peak loads: mean ageing over the window, its P90 across shapes, and hours above 120 C."""
    n, m = int(60 / P["dt"]), len(peaks)
    amb = np.repeat(ambient_hourly, n)
    prof = np.stack([np.repeat(load_profile(ambient_hourly, s), n) for s in shapes], axis=1)          # steps x shapes
    th = simulate((prof[:, :, None] * peaks[None, None, :]).reshape(len(amb), -1), amb).reshape(len(amb), len(shapes), m)
    mean, hot = ageing_rate(th).mean(axis=0), (th > 120).sum(axis=0) * P["dt"] / 60
    return {"peaks": peaks, "ageing": mean.mean(axis=0), "ageing_p90": np.quantile(mean, 0.9, axis=0), "hours_120": hot.mean(axis=0)}


def verify() -> dict:
    """The standard's rated point, the closed form at 1.2 per unit, and the 6 C doubling."""
    steps = int(3 * 24 * 60 / P["dt"])
    ode = float(simulate(np.full((steps, 1), 1.2), np.full(steps, 30.0))[-1, 0])
    out = {"rated_hot_spot": float(steady_hot_spot(1.0, 20.0)), "rated_ageing": float(ageing_rate(steady_hot_spot(1.0, 20.0))),
           "ode_1p2": round(ode, 3), "closed_form_1p2": round(float(steady_hot_spot(1.2, 30.0)), 3),
           "doubling": float(ageing_rate(104.0) / ageing_rate(98.0))}
    out["passed"] = bool(abs(out["rated_hot_spot"] - 98) < 1e-9 and abs(out["ode_1p2"] - out["closed_form_1p2"]) < 0.01 and abs(out["doubling"] - 2) < 1e-9)
    return out
