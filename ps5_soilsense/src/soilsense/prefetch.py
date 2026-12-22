"""Download and cache all public weather the pipeline and the app need (run once, needs internet)."""
from __future__ import annotations

import argparse
import time

from . import physics
from .config import cfg, locations


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-climatology", action="store_true")
    args = ap.parse_args()
    w = cfg()["weather"]
    towns = list(locations()["towns"])
    t0 = time.time()
    for i, key in enumerate(towns, 1):
        physics.town_daily(key, w["start"], w["end"])
        print(f"[{i}/{len(towns)}] bill-period weather ready: {key}  ({time.time() - t0:.0f}s)", flush=True)
    if not args.skip_climatology:
        calc = locations()["calculator_towns"]
        for i, key in enumerate(calc, 1):
            physics.monthly_climatology(key)
            print(f"[{i}/{len(calc)}] climatology ready: {key}  ({time.time() - t0:.0f}s)", flush=True)
    print("weather cache complete")


if __name__ == "__main__":
    main()
