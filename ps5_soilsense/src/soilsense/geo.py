"""Map circle / division text to a public town coordinate."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .config import locations


@dataclass(frozen=True)
class Town:
    key: str
    lat: float
    lon: float
    soil_class: str
    district: str


def town(key: str) -> Town:
    loc = locations()
    if key == "state_centre":
        t = loc["state_centre"]
    else:
        t = loc["towns"][key]
    return Town(key, float(t["lat"]), float(t["lon"]), t["soil_class"], t["district"])


def _norm(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)) or text is pd.NA:
        return ""
    return re.sub(r"[^A-Z0-9 ]+", " ", str(text).upper()).strip()


def match_town(division: object, circle: object = None, sub_division: object = None) -> tuple[str, str]:
    """Return (town_key, match_level) with match_level in division/code/circle/state."""
    loc = locations()
    div = _norm(division)
    sub = _norm(sub_division)
    # 1. full names inside division or sub-division text (longest keyword first)
    for kw in sorted(loc["name_keywords"], key=len, reverse=True):
        if kw in div:
            return loc["name_keywords"][kw], "division"
    for kw in sorted(loc["name_keywords"], key=len, reverse=True):
        if kw in sub:
            return loc["name_keywords"][kw], "sub_division"
    # 2. division code prefix such as "CED", "KED1", "BCDD-2"
    first = div.split(" ")[0] if div else ""
    first = re.sub(r"\d+$", "", first)
    for code in sorted(loc["code_prefixes"], key=len, reverse=True):
        if first == code or first.startswith(code):
            return loc["code_prefixes"][code], "code"
    # 3. circle
    circ = _norm(circle)
    for kw, key in loc["circles"].items():
        if kw in circ:
            return key, "circle"
    return "state_centre", "state"


def assign_towns(df: pd.DataFrame) -> pd.DataFrame:
    """Add town_key, match_level, lat, lon, soil_class for every row (vectorised over unique combos)."""
    keys = df[["division", "circle", "sub_division"]].astype("string").fillna("").drop_duplicates()
    rows = []
    for d, c, s in keys.itertuples(index=False):
        k, level = match_town(d, c, s)
        t = town(k)
        rows.append((d, c, s, k, level, t.lat, t.lon, t.soil_class))
    lut = pd.DataFrame(rows, columns=["division", "circle", "sub_division", "town_key", "match_level",
                                      "lat", "lon", "soil_class"])
    left = df.copy()
    for col in ("division", "circle", "sub_division"):
        left[col] = left[col].astype("string").fillna("")
    return left.merge(lut, on=["division", "circle", "sub_division"], how="left")
