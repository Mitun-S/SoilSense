"""Records in, a ranked list of transformers out.

What the released data allows: maintenance records carry their own transformer id, with no link to the asset list.
So the model rests on each unit's own past records and notes. Load and heat are added only for units whose name
or feeder text can be matched to the asset list, and the match rate is reported.

Everything used to rank a window is dated before that window starts.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import thermal

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config" / "trafolife.yaml").read_text(encoding="utf-8"))
KINDS = ("breakdown", "corrective", "preventive")
CLUES = {   # crew words, English and transliterated
    "oil": r"\boil\b|leak|seepage|top ?up|tel kam|silica|breather",
    "overheating": r"over ?heat|\bhot\b|burn|smell|discolou?r|garam|temperature",
    "fuse": r"fuse|mccb|trip|\bdo\b|blown",
    "bushing": r"bushing|terminal|spark|flash|lug|jumper",
    "earthing": r"earth|neutral|ground",
    "overload": r"over ?load|imbalance|unbalance|extra load|one phase|low voltage",
    "weather": r"water|rain|lightning|\bla\b|arrester|tree|animal|cyclone",
    "winding": r"wind(ing)?\b|rewound|insulation|megger|\bir\b|short|core",
}


# ---------- reading ----------
def data_dir() -> Path:
    p = os.environ.get(CFG["data_env"])
    if not p:
        raise RuntimeError(f"set {CFG['data_env']} to the statement_4 folder")
    return Path(p)


def kind_of(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.lower().fillna("")
    out = pd.Series("other", index=s.index)
    for k in ("preventive", "corrective", "breakdown"):
        out[t.str.contains(k[:5])] = k
    return out


def records(folder: Path, split: str) -> pd.DataFrame:
    d = pd.read_parquet(folder / split / "maintenance_notifications.parquet")
    d["kind"] = kind_of(d["notification_type"])
    d["date"] = pd.to_datetime(d["notif_date"]).fillna(pd.to_datetime(d["malfunct_start"]))
    d["unit"] = d["dt_maint_id"].astype(str)
    d["note"] = (d["notification_text"].astype("string").fillna("") + " . " + d["parts_serviced"].astype("string").fillna("")).str.lower()
    d["place"] = (d["functional_location_text"].astype("string").fillna("") + " " + d["equipment_text"].astype("string").fillna("")).str.lower()
    if split == "train" and not (d["kind"] == "breakdown").any():
        raise ValueError("no breakdown records recognised")
    keep = d["dt_maint_id"].notna() & d["date"].notna()        # no unit number or no date: cannot be used for a unit
    out = d[keep].sort_values("date").reset_index(drop=True)
    out.attrs["left_out"] = int((~keep).sum())
    return out


# ---------- link to the asset list, load and heat ----------
def norm(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def link(units: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Exact id first, then character similarity of names with a clear winner. Every link keeps its method."""
    n = len(units)
    row, how, score = np.full(n, -1), np.full(n, "none", dtype=object), np.zeros(n)
    ids = units["unit"].astype(str).to_numpy()
    for col in ("dt_id", "dt_loading_key"):
        pos = {v: i for i, v in enumerate(master[col].astype(str))}
        hit = np.array([pos.get(u, -1) for u in ids])
        use = (row < 0) & (hit >= 0)
        row[use], how[use], score[use] = hit[use], "id", 1.0
    name, text = norm(master["dt_name"]) + " " + norm(master["feeder_name"]), norm(units["place"]).reset_index(drop=True)
    left = np.flatnonzero((row < 0) & (text.str.len() > 3).to_numpy())
    if len(left):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(pd.concat([name, text]))
        sim = (v.transform(text.iloc[left]) @ v.transform(name).T).toarray()
        top = np.sort(sim, axis=1)[:, -2:]
        good = (top[:, 1] >= CFG["join"]["min_similarity"]) & (top[:, 1] - top[:, 0] >= CFG["join"]["min_margin"])
        row[left[good]], how[left[good]], score[left[good]] = sim[good].argmax(axis=1), "text", top[good, 1]
    return pd.DataFrame({"unit": ids, "row": row.astype(int), "how": how, "score": score})


def peaks(master: pd.DataFrame, loading: pd.DataFrame) -> pd.Series:
    """Highest May 2026 load of each asset as a share of its rating; feeder median, then overall, where missing."""
    k = loading["peak_kva_avg_8_slots"] / loading["dt_capacity_kva"].replace(0, np.nan)
    by = k.clip(0, 3).groupby(loading["dt_loading_key"].astype(str)).max()
    out = master["dt_loading_key"].astype(str).map(by)
    known = out.notna()
    out = out.fillna(out.groupby(master["feeder_name"].astype(str)).transform("median")).fillna(out.median())
    return pd.DataFrame({"peak": out, "peak_known": known})


def ambient(start: str, end: str) -> np.ndarray:
    """Hourly air temperature, NASA POWER, cached. Only a public coordinate is sent."""
    f = ROOT / "artifacts" / f"t2m_{start}_{end}.npy"
    if f.exists():
        return np.load(f)
    w = CFG["weather"]
    r = requests.get("https://power.larc.nasa.gov/api/temporal/hourly/point", timeout=120, params=dict(
        parameters="T2M", community="RE", latitude=w["lat"], longitude=w["lon"], start=start.replace("-", ""), end=end.replace("-", ""), format="JSON"))
    r.raise_for_status()
    a = pd.Series(r.json()["properties"]["parameter"]["T2M"], dtype=float).replace(-999, np.nan).interpolate(limit_direction="both").to_numpy()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, a)
    return a


def heat(peak: pd.Series, start: str, end: str) -> pd.DataFrame:
    lo, hi, step = CFG["thermal"]["peak_grid"]
    f = ROOT / "artifacts" / f"heat_{start}_{end}_{CFG['thermal']['shapes']}.npz"
    if not f.exists():
        air = ambient(start, end)
        parts = [thermal.window_table(air[k:k + 31 * 24], np.arange(lo, hi + step / 2, step), thermal.day_shapes(CFG["thermal"]["shapes"], CFG["seed"]))
                 for k in range(0, len(air), 31 * 24) if len(air[k:k + 31 * 24]) >= 24]                  # month by month keeps memory small
        w = [min(31 * 24, len(air) - 31 * 24 * i) for i in range(len(parts))]
        t = {c: np.average([p[c] for p in parts], axis=0, weights=w) for c in ("peaks", "ageing", "ageing_p90")}
        np.savez(f, hours_120=np.sum([p["hours_120"] for p in parts], axis=0), **t)
    t = np.load(f)
    return pd.DataFrame({c: np.interp(peak.clip(lo, hi), t["peaks"], t[c]) for c in ("ageing", "ageing_p90", "hours_120")}, index=peak.index)


# ---------- features ----------
def features(units: list[str], past: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """One row per unit from records dated before `start`. A unit with no earlier record keeps zeros and a flag."""
    past = past[past["date"] < start]
    X = pd.DataFrame(index=pd.Index(units, name="unit"))
    days = (start - past["date"]).dt.days
    for k in KINDS:
        g = past[past["kind"] == k]
        X[f"n_{k}"] = g.groupby("unit").size()
        X[f"days_since_{k}"] = days[g.index].groupby(g["unit"]).min()
    X["n_recent_90"] = past[days <= 90].groupby("unit").size()
    X["down_hours"] = ((pd.to_datetime(past["malfunct_end"]) - pd.to_datetime(past["malfunct_start"])).dt.total_seconds() / 3600).clip(0, 240).groupby(past["unit"]).sum()
    for name, rx in CLUES.items():
        X[f"clue_{name}"] = past["note"].str.contains(rx, regex=True).astype(float).groupby(past["unit"]).sum()
    X["seen_before"] = X.index.isin(past["unit"]).astype(float)
    for c in X.columns:
        X[c] = X[c].fillna(400.0 if c.startswith("days_since") else 0.0)
        if c.startswith("days_since"):
            X[c] = np.exp(-X[c].clip(upper=400) / 90)           # recency: 1 today, about 0.37 after 90 days
        elif c.startswith(("n_", "clue_", "down")):
            X[c] = np.log1p(X[c])
    return X.astype(float)


class NoteText:
    """Character n-grams of a unit's earlier notes, reduced to a few numbers. Learned on training notes only."""

    def fit(self, notes: pd.Series):
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=4000, sublinear_tf=True)
        T = self.v.fit_transform(notes)
        self.s = TruncatedSVD(min(CFG["model"]["text_dims"], max(1, min(T.shape) - 1)), random_state=CFG["seed"]).fit(T)
        return self

    def transform(self, units: list[str], past: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
        t = past[past["date"] < start].groupby("unit")["note"].agg(" ".join).reindex(units).fillna("")
        Z = self.s.transform(self.v.transform(t))
        return pd.DataFrame(Z, index=pd.Index(units, name="unit"), columns=[f"text_{i}" for i in range(Z.shape[1])])


BLOCKS = {"history": ("n_", "days_since", "down", "seen"), "notes": ("clue_", "text_"), "heat": ("peak", "ageing", "hours", "rating", "linked")}


def columns(X: pd.DataFrame, blocks) -> list[str]:
    return [c for c in X.columns if any(c.startswith(BLOCKS[b]) for b in blocks)]


def window(rec: pd.DataFrame, start, end) -> tuple[list[str], np.ndarray]:
    """Units with any record in the window (how the released candidate list is formed) and whether one broke down in it."""
    w = rec[(rec["date"] >= start) & (rec["date"] <= end)]
    y = w.assign(b=w["kind"].eq("breakdown")).groupby("unit")["b"].max()
    return list(y.index), y.to_numpy(int)


# ---------- scoring ----------
def order(score: np.ndarray, rng) -> np.ndarray:
    return np.lexsort((rng.random(len(score)), -np.asarray(score, float)))


def recall_at(y: np.ndarray, score: np.ndarray, share: float, n: int = 200, seed: int = 0) -> float:
    """Share of breakdowns inside the top of the list. Ties are broken at random and averaged."""
    k, rng = max(1, int(round(share * len(y)))), np.random.default_rng(seed)
    return float(np.mean([y[order(score, rng)[:k]].sum() for _ in range(n)]) / max(1, y.sum()))


def interval(y, score, share, other=None) -> dict:
    rng, a, d = np.random.default_rng(CFG["seed"]), [], []
    for _ in range(CFG["bootstrap"]):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        r = recall_at(y[i], score[i], share, 5, int(rng.integers(1e9)))
        a.append(r)
        if other is not None:
            d.append(r - recall_at(y[i], other[i], share, 5, int(rng.integers(1e9))))
    out = {"ci90": [round(float(np.quantile(a, q)), 3) for q in (0.05, 0.95)]}
    if other is not None:
        out["better_in"] = round(float(np.mean(np.array(d) > 0)), 3)
    return out


def make_model(kind: str, C: float):
    if kind == "trees":
        return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=80, min_samples_leaf=15, l2_regularization=5.0, random_state=CFG["seed"])
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def fit_score(kind, C, X, y, Xn) -> np.ndarray:
    if len(np.unique(y)) < 2:
        return np.zeros(len(Xn))
    return make_model(kind, C).fit(X, y).predict_proba(Xn)[:, 1]


def average_precision(y, s) -> float:
    return float(average_precision_score(y, s)) if y.sum() else float("nan")
