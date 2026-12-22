"""A stronger second model, and the rule that decides whether it replaces the first one.

The first model learns generation G directly. But every bill already tells us the exported units E, and
G = E + S, where S is the solar the home used itself. So the challenger learns only the unknown part:

    S / (physics energy x kW)      weighted by physics energy x kW, absolute error

which is the monthly error (WAPE) itself, with size and season already divided out. On top of that:
  home view    all bills of a home (import and export only) describe each of its bills
  second view  the same learner on G / (physics energy x kW)
  blend        non-negative weights over both views, the first model and the Bayesian inversion
  smoothing    bills of one home are pulled towards that home's own level
  third view   randomised trees on the same unknown part, for errors that differ from the boosted ones
  5 seeds      averaged
Blend, smoothing and ranges are chosen on out-of-fold predictions of training homes.

Second attempt. The first one did not meet the rule on the challenge data. This one calibrates its ranges on ten
folds instead of five (so the models it is calibrated on are closer to the final one), removes the remaining bias
fully, and adds the third view. The rule itself is unchanged, and both attempts are reported.

The comparison is nested: for each outer fold the challenger is tuned, blended and calibrated on the other
homes only. The first model keeps the settings it was tuned with on all training homes, which can only
favour it. The rule in config (adopt_if) was fixed before the run. No validation or test home is read here.

    python -m soilsense.challenger [--synthetic] [--trials N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from sklearn.ensemble import ExtraTreesRegressor

from . import audit, clean, features, io, schema, splits
from .bayes import BayesCalibration
from .config import RunPaths, cfg, write_parquet_atomic
from .models import SoilSenseModel, _fit_one, _predict, _xy, fast_mode, physics_bounds, wape

HOME_VIEW = ["hv_e", "hv_i", "hv_balance", "hv_proxy", "hv_e_dev", "hv_i_dev", "hv_bills"]
COMPONENTS = ["self_use", "ratio", "random_trees", "first_model", "bayes"]
ATTEMPT = 2


def load_train(paths: RunPaths) -> pd.DataFrame:
    """Training homes only. The seasonal index also comes from training homes only."""
    fl = audit.load_flags(paths)
    d = clean.run(io.load_split(paths, "train"), lag_days=int(fl["install_lag_days"]),
                  cumulative_gaps=bool(fl.get("cumulative_gaps", True)))
    return features.build(d, features.seasonal_index([d]))


def ppk_of(d: pd.DataFrame) -> np.ndarray:
    return (d["phys_post"] * d["kwp_clean"]).clip(lower=1e-6).to_numpy(float)


def home_view(df: pd.DataFrame) -> pd.DataFrame:
    """Per home, totals over its bills after installation. Uses import and export, never generation."""
    out = df.copy()
    post = (out["install_frac"] > 0) & (out["phys_post"] > 0)
    ppk = (out["phys_post"] * out["kwp_clean"]).where(post)
    home = out[schema.ID]
    tot = ppk.groupby(home).transform("sum").replace(0, np.nan)
    for name, col in (("hv_e", schema.EXPORT), ("hv_i", schema.IMPORT), ("hv_balance", "g_balance"), ("hv_proxy", "self_use_proxy")):
        out[name] = out[col].where(post).groupby(home).transform("sum") / tot
    out["hv_e_dev"] = out[schema.EXPORT] / ppk - out["hv_e"]
    out["hv_i_dev"] = out[schema.IMPORT] / ppk - out["hv_i"]
    out["hv_bills"] = post.groupby(home).transform("sum")
    return out


def blend_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights >= 0 summing to 1 that minimise the total absolute error (a linear programme)."""
    n, k = P.shape
    c = np.r_[np.zeros(k), np.ones(2 * n)]
    eye = sparse.identity(n)
    A = sparse.vstack([sparse.hstack([P, eye, -eye]), sparse.csr_matrix(np.r_[np.ones(k), np.zeros(2 * n)])]).tocsc()
    r = linprog(c, A_eq=A, b_eq=np.r_[y, 1.0], bounds=[(0, None)] * (k + 2 * n), method="highs")
    if not r.success:
        return np.full(k, 1 / k)
    w = np.clip(r.x[:k], 0, None)
    return w / w.sum()


def smooth(g: np.ndarray, ppk: np.ndarray, home: np.ndarray, lam: float) -> np.ndarray:
    """Pull each bill's performance level towards the home's own level across its bills."""
    s = pd.DataFrame({"g": g, "p": ppk, "h": home})
    level = s.groupby("h")["g"].transform("sum") / s.groupby("h")["p"].transform("sum")
    return (1 - lam) * g + lam * level.to_numpy() * ppk


def conformal_q(score: np.ndarray, level: float) -> float:
    n = len(score)
    return float(np.sort(score)[min(n, math.ceil((n + 1) * level)) - 1]) if n else 0.0


class Challenger:
    def __init__(self, first: SoilSenseModel, trials: int | None = None, seeds: int | None = None):
        c = cfg()["challenger"]
        self.first = first                      # gives the first model's tuned settings and feature list
        self.trials = trials or (6 if fast_mode() else c["trials"])
        self.seeds = seeds or (2 if fast_mode() else c["seeds"])
        self.cols = features.feature_list(physics=True, bayes=first.bayes_used, baseline=True) + HOME_VIEW
        self.report: dict = {}

    # ---------- learners ----------
    def _lgb(self, params: dict, seed: int, alpha: float | None = None) -> lgb.LGBMRegressor:
        base = dict(objective="regression_l1", subsample_freq=1, verbose=-1, num_threads=1, deterministic=True,
                    force_row_wise=True, random_state=cfg()["seed"] + seed)
        base.update(params)
        if alpha is not None:
            base.update(objective="quantile", alpha=alpha)
        return lgb.LGBMRegressor(**base)

    def _oof(self, X, t, w, folds, params, alpha=None, seed=0) -> np.ndarray:
        def one(k):
            a, b = folds != k, folds == k
            m = self._lgb(params, seed, alpha).fit(X[a], t[a], sample_weight=None if w is None else w[a])
            return b, m.predict(X[b])

        out = np.zeros(len(t))
        for b, p in joblib.Parallel(n_jobs=5, prefer="threads")(joblib.delayed(one)(k) for k in np.unique(folds)):
            out[b] = p
        return out

    @staticmethod
    def _trees() -> ExtraTreesRegressor:
        return ExtraTreesRegressor(400, min_samples_leaf=3, max_features=0.5, n_jobs=5, random_state=cfg()["seed"])

    @staticmethod
    def _numbers(X: pd.DataFrame) -> np.ndarray:
        """Plain numbers for the randomised trees: category codes are left out, gaps become a far-away value."""
        return X.select_dtypes("number").fillna(-9.0).to_numpy(np.float32)

    def _oof_trees(self, X, t, w, folds) -> np.ndarray:
        N, out = self._numbers(X), np.zeros(len(t))
        for k in np.unique(folds):
            a, b = folds != k, folds == k
            out[b] = self._trees().fit(N[a], t[a], sample_weight=w[a]).predict(N[b])
        return out

    def _tune(self, X, d, y, e, ppk, folds) -> dict:
        def trial_fn(t: optuna.Trial) -> float:
            p = {"n_estimators": t.suggest_int("n_estimators", 150, 1200, step=50),
                 "learning_rate": t.suggest_float("learning_rate", 0.01, 0.08, log=True),
                 "num_leaves": t.suggest_int("num_leaves", 6, 48),
                 "min_child_samples": t.suggest_int("min_child_samples", 10, 150),
                 "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                 "subsample": t.suggest_float("subsample", 0.5, 1.0),
                 "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                 "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)}
            return wape(y, physics_bounds(d, e + self._oof(X, (y - e) / ppk, ppk, folds, p) * ppk))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg()["seed"]))
        study.enqueue_trial({"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 24, "min_child_samples": 30,
                             "colsample_bytree": 0.8, "subsample": 0.8, "reg_alpha": 0.001, "reg_lambda": 1.0})
        study.optimize(trial_fn, n_trials=self.trials)
        self.report["best_inner_wape"] = round(study.best_value, 4)
        return dict(study.best_params)

    # ---------- training ----------
    def fit(self, d: pd.DataFrame, params: dict | None = None) -> Challenger:
        """params: skip the search and use these settings. d: bills after installation with a trusted label, already passed through the Bayesian layer."""
        d = d.copy()
        X = _xy(d, self.cols)
        y, e, ppk = d[schema.TARGET].to_numpy(float), d[schema.EXPORT].to_numpy(float), ppk_of(d)
        home = d[schema.ID].astype(str).to_numpy()
        folds = splits.consumer_folds(d)
        self.params = params or self._tune(X, d, y, e, ppk, folds)
        folds = splits.consumer_folds(d, n_folds=10)          # finer folds for blending and ranges
        f = self.first
        comp = {"self_use": np.mean([e + self._oof(X, (y - e) / ppk, ppk, folds, self.params, seed=s) * ppk for s in range(self.seeds)], axis=0),
                "ratio": np.mean([self._oof(X, y / ppk, ppk, folds, self.params, seed=s) * ppk for s in range(self.seeds)], axis=0),
                "random_trees": e + self._oof_trees(X, (y - e) / ppk, ppk, folds) * ppk,
                "first_model": f._cv_preds(d, f.cols_full, f.objective, f.params), "bayes": np.nan_to_num(d["g_bayes"].to_numpy(float))}
        P = np.column_stack([physics_bounds(d, comp[c]) for c in COMPONENTS])
        self.weights = blend_weights(P, y)
        mix = P @ self.weights
        grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        self.lam = min(grid, key=lambda v: wape(y, physics_bounds(d, smooth(mix, ppk, home, v))))
        p50 = physics_bounds(d, smooth(mix, ppk, home, self.lam))
        # absolute error favours the median; if that under- or over-promises in total, scale the learned part
        gap, part = float(y.sum() - p50.sum()), float((p50 - e).clip(min=0).sum())
        self.scale = 1.0 if part <= 0 else 1.0 + gap / part
        p50 = self._scaled(d, p50, e)
        # ranges: quantiles of the same unknown part, conformal step in units of physics energy, per circle
        t = (y - p50) / ppk
        lo, hi = (self._oof(X, t, None, folds, self.params, alpha=a) for a in (0.10, 0.90))
        score = np.maximum(np.minimum(lo, 0) - t, t - np.maximum(hi, 0))
        level, circle = cfg()["model"]["coverage_target"], d["circle"].astype(str).to_numpy()
        self.q_all = conformal_q(score, level)
        self.q = {c: conformal_q(score[circle == c], level) for c in np.unique(circle) if (circle == c).sum() >= 100}
        # final learners on all rows
        def many(target, w):
            return joblib.Parallel(n_jobs=5, prefer="threads")(
                joblib.delayed(lambda s: self._lgb(self.params, s).fit(X, target, sample_weight=w))(s) for s in range(self.seeds))
        self.m_self, self.m_ratio = many((y - e) / ppk, ppk), many(y / ppk, ppk)
        self.m_trees = self._trees().fit(self._numbers(X), (y - e) / ppk, sample_weight=ppk)
        self.m_first = _fit_one(_xy(d, f.cols_full), y, home, f.objective, f.params)
        self.m_lo, self.m_hi = (self._lgb(self.params, 0, a).fit(X, t) for a in (0.10, 0.90))
        self.report.update(weights={c: round(float(w), 4) for c, w in zip(COMPONENTS, self.weights)}, smoothing=self.lam,
                           scale=round(self.scale, 4), params=self.params, features=len(self.cols), seeds=self.seeds, trials=self.trials,
                           oof_wape={c: round(wape(y, P[:, i]), 4) for i, c in enumerate(COMPONENTS)}, oof_wape_final=round(wape(y, p50), 4))
        return self

    def _scaled(self, d, g, e) -> np.ndarray:
        return physics_bounds(d, e + (g - e).clip(min=0) * self.scale)

    # ---------- prediction ----------
    def predict(self, d: pd.DataFrame) -> pd.DataFrame:
        """d: bills after installation, passed through the Bayesian layer and home_view of ALL the home's bills."""
        X, e, ppk = _xy(d, self.cols), d[schema.EXPORT].to_numpy(float), ppk_of(d)
        f = self.first
        comp = {"self_use": e + np.mean([m.predict(X) for m in self.m_self], axis=0) * ppk,
                "ratio": np.mean([m.predict(X) for m in self.m_ratio], axis=0) * ppk,
                "random_trees": e + self.m_trees.predict(self._numbers(X)) * ppk,
                "first_model": _predict(self.m_first, _xy(d, f.cols_full), f.objective), "bayes": np.nan_to_num(d["g_bayes"].to_numpy(float))}
        P = np.column_stack([physics_bounds(d, comp[c]) for c in COMPONENTS])
        raw = smooth(P @ self.weights, ppk, d[schema.ID].astype(str).to_numpy(), self.lam)
        g = self._scaled(d, physics_bounds(d, raw), e)
        q = d["circle"].astype(str).map(lambda c: self.q.get(c, self.q_all)).to_numpy(float)
        lo = np.maximum(g + (np.minimum(self.m_lo.predict(X), 0) - q) * ppk, e)
        hi = g + (np.maximum(self.m_hi.predict(X), 0) + q) * ppk
        return pd.DataFrame({"p10": np.minimum(lo, g), "p50": g, "p90": np.maximum(hi, g), "clipped_low": raw < e - 1e-9,
                             "clipped_high": raw > physics_bounds(d, raw) + 1e-9}, index=d.index)


class SoilSenseV2:
    """The adopted challenger behind the same interface as SoilSenseModel, keeping the first model's columns."""

    def __init__(self, first: SoilSenseModel, trials: int | None = None, seeds: int | None = None):
        self.first, self.bayes, self.ch = first, first.bayes, Challenger(first, trials, seeds)
        self.cv_report = dict(first.cv_report)

    def fit(self, train: pd.DataFrame) -> SoilSenseV2:
        d = home_view(self.bayes.transform(train))
        self.ch.fit(self.first._train_rows(d))
        self.cv_report["challenger"] = self.ch.report
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self.first.predict(df)
        d = home_view(self.bayes.transform(df))
        row = out["post_gate"].to_numpy(bool) & (d["phys_post"] > 0).to_numpy()
        p = self.ch.predict(d[row])
        out["M3_v1"] = out["M3_full"]
        for c in ("p10", "p50", "p90"):
            out[c] = 0.0
            out.loc[row, c] = p[c].to_numpy()
        for c in ("clipped_low", "clipped_high"):
            out[c] = False
            out.loc[row, c] = p[c].to_numpy(bool)
        out["M3_full"] = out["p50"]
        out["consumption_hat"] = d[schema.IMPORT] - d[schema.EXPORT] + out["M3_full"]
        out["self_use_hat"] = (out["M3_full"] - d[schema.EXPORT]).clip(lower=0)
        return out

    def feature_importance(self, top: int = 15) -> list[dict]:
        g = np.mean([m.booster_.feature_importance("gain") for m in self.ch.m_self], axis=0)
        imp = pd.Series(g / g.sum(), index=self.ch.cols).sort_values(ascending=False)
        groups = {k: round(float(imp[imp.index.isin(c)].sum()), 4) for k, c in features.GROUPS.items()}
        groups["baseline"] = round(groups["baseline"] + float(imp[imp.index.isin(HOME_VIEW)].sum()), 4)
        self.cv_report["importance_by_group"] = groups
        return [{"feature": k, "gain_share": round(float(v), 4)} for k, v in imp.head(top).items()]


# ---------- the comparison ----------
def decide(y, first, second, lo, hi, home, n_boot: int = 2000) -> dict:
    """Apply the fixed rule to out-of-fold predictions of training homes."""
    rule = cfg()["challenger"]["adopt_if"]
    _, inv = np.unique(np.asarray(home, str), return_inverse=True)
    n = inv.max() + 1
    a, b, t = (np.bincount(inv, v, n) for v in (np.abs(y - first), np.abs(y - second), y))
    w = np.random.default_rng(cfg()["seed"]).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    gain = (w @ a - w @ b) / (w @ t)
    cover, bias = float(np.mean((y >= lo) & (y <= hi))), float((second.sum() - y.sum()) / y.sum())
    out = {"homes": int(n), "bills": int(len(y)), "first_wape": round(wape(y, first), 4), "second_wape": round(wape(y, second), 4),
           "gain_ci90": [round(float(np.quantile(gain, q)), 4) for q in (0.05, 0.95)], "share_of_resamples_better": round(float(np.mean(gain > 0)), 4),
           "coverage": round(cover, 4), "bias": round(bias, 4)}
    out["checks"] = {"lower_error": out["share_of_resamples_better"] >= rule["min_share_of_resamples_better"],
                     "coverage": rule["coverage"][0] <= cover <= rule["coverage"][1], "bias": abs(bias) <= rule["max_abs_bias"]}
    out["adopted"] = all(out["checks"].values())
    return out


def _stamp(first: SoilSenseModel, trials: int, rows: int) -> str:
    key = json.dumps([cfg()["challenger"], cfg()["seed"], first.params, first.objective, trials, rows], sort_keys=True, default=str)
    return hashlib.sha1((key + Path(__file__).read_text(encoding="utf-8")).encode()).hexdigest()[:10]


def compare(train: pd.DataFrame, first: SoilSenseModel, folder: Path, trials: int | None = None, bayes_settings: dict | None = None) -> dict:
    """Nested comparison with one saved file per outer fold, so an interrupted run carries on where it stopped."""
    folder.mkdir(parents=True, exist_ok=True)
    outer = splits.consumer_folds(train, n_folds=cfg()["challenger"]["outer_folds"], seed=cfg()["seed"] + 11)
    n_trials = trials or (6 if fast_mode() else cfg()["challenger"]["trials"])
    stamp = _stamp(first, n_trials, len(train))

    def fold(k):
        f, r = folder / f"fold_{k}_{stamp}.parquet", folder / f"fold_{k}_{stamp}.json"
        if not (f.exists() and r.exists()):
            tr, te = train[outer != k], train[outer == k]
            b = BayesCalibration(bayes_settings).fit(tr)
            dtr, dte = (first._train_rows(home_view(b.transform(x))) for x in (tr, te))
            m = Challenger(first, n_trials).fit(dtr)
            p = m.predict(dte)
            one = pd.DataFrame({"home": dte[schema.ID].astype(str), "division": dte["division"].astype(str), "month": dte["bill_month"],
                                "imp": dte[schema.IMPORT], "exp": dte[schema.EXPORT], "y": dte[schema.TARGET],
                                "thumb": 4.0 * dte["bill_days"] * dte["install_frac"] * dte["kwp_clean"], "physics": 0.92 * ppk_of(dte),
                                "first": physics_bounds(dte, _predict(m.m_first, _xy(dte, first.cols_full), first.objective)),
                                "lo": p["p10"], "second": p["p50"], "hi": p["p90"]})
            r.write_text(json.dumps(m.report, default=float), encoding="utf-8")
            write_parquet_atomic(one, f)
        return pd.read_parquet(f), json.loads(r.read_text(encoding="utf-8"))

    done = joblib.Parallel(n_jobs=cfg()["challenger"]["parallel_folds"])(joblib.delayed(fold)(k) for k in np.unique(outer))
    parts, reports = [x[0] for x in done], [x[1] for x in done]
    o = pd.concat(parts, ignore_index=True)
    out = decide(*(o[c].to_numpy(float) for c in ("y", "first", "second", "lo", "hi")), o["home"].to_numpy())
    out["mean_weights"] = {c: round(float(np.mean([x["weights"][c] for x in reports])), 3) for c in COMPONENTS}
    out["component_wape"] = {c: round(float(np.mean([x["oof_wape"][c] for x in reports])), 4) for c in COMPONENTS}
    out["attempt"] = ATTEMPT
    out["settings"] = min(reports, key=lambda x: x["best_inner_wape"])["params"]
    out["rule"], out["trials"], out["stamp"] = cfg()["challenger"]["adopt_if"], n_trials, stamp
    return out


def run(paths: RunPaths, trials: int | None = None) -> dict:
    first = joblib.load(paths.artifacts / "model.joblib")
    before, keep = paths.reports / "challenge.json", paths.reports / "challenge_attempt1.json"
    if before.exists() and not keep.exists():
        shutil.copy(before, keep)                      # the first attempt stays on record
    out = compare(load_train(paths), first, paths.artifacts / "challenge", trials)
    (paths.reports / "challenge.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("first_wape", "second_wape", "share_of_resamples_better", "coverage", "bias", "adopted")}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--trials", type=int, default=None)
    a = ap.parse_args()
    run(RunPaths("synthetic" if a.synthetic else "real"), a.trials)
