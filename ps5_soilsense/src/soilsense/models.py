"""Model ladder M0-M4 (report §9.3), install gate, Optuna search and conformalised quantiles (S7).

M0   thumb rule: 4 kWh/kWp/day over the part of the bill after installation
M1   physics only: pvlib energy x kWp x 0.92
M1b  export scaling: E / median(E/G) learned on train (a strong naive baseline)
M2   boosting on the raw bill fields only
M2b  + the before/after self-use baseline (what the home used before solar)
M2c  + physics per bill (no Bayesian layer)
M3a  Bayesian inversion alone: E / (1 - phi) with the division level as fallback
M3   full bill inversion: bills + baseline + physics + Bayesian calibration, inside physics bounds
M4   M3 with conformalised P10-P90 bands (Mondrian by circle)
A_*  drop-one-group checks reported next to the ladder
"""
from __future__ import annotations

import math
import os
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from . import features, schema, splits
from .bayes import BayesCalibration
from .config import cfg

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_NAMES = ["M0_thumb", "M1_physics", "M1b_export_scaled", "M2_boost_bills_only", "M2b_plus_baseline",
               "M2c_plus_physics", "M3a_bayes_inversion", "M3_full"]
ABLATION_NAMES = ["A_full_minus_baseline", "M3_v1"]      # M3_v1: the first model, when a second one was adopted
# boosting variants: name -> feature-list switches (physics, bayes, baseline)
VARIANTS = {
    "M2_boost_bills_only": dict(physics=False, bayes=False, baseline=False),
    "M2b_plus_baseline": dict(physics=False, bayes=False, baseline=True),
    "M2c_plus_physics": dict(physics=True, bayes=False, baseline=True),
    "A_full_minus_baseline": dict(physics=True, bayes=True, baseline=False),
}


def fast_mode() -> bool:
    return os.environ.get("SOILSENSE_FAST", "0") == "1"


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = np.abs(y).sum()
    return float(np.abs(y - p).sum() / d) if d > 0 else float("nan")


def _xy(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = df[cols].copy()
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X


def _to_target(y: np.ndarray, objective: str) -> np.ndarray:
    return np.log1p(y) if objective == "l2_log" else y


def _from_target(p: np.ndarray, objective: str) -> np.ndarray:
    return np.expm1(p) if objective == "l2_log" else p


def _lgb_params(objective: str, params: dict, alpha: float | None = None, cols: list[str] | None = None) -> dict:
    base = dict(cfg()["model"]["lgb_base"])
    params = dict(params)
    mono = params.pop("monotone", False)
    base.update(params)
    if mono and cols is not None:
        base["monotone_constraints"] = [1 if c in features.MONOTONE_UP else 0 for c in cols]
        base["monotone_constraints_method"] = "advanced"
    base["random_state"] = cfg()["seed"]
    if alpha is not None:
        base.update(objective="quantile", alpha=alpha)
    elif objective == "l2_log":
        base["objective"] = "regression"
    elif objective == "tweedie":
        base.update(objective="tweedie", tweedie_variance_power=params.get("tweedie_variance_power", 1.3))
    elif objective == "huber":
        base.update(objective="huber", alpha=params.get("huber_alpha", 30.0))
    if base.get("objective") != "tweedie":
        base.pop("tweedie_variance_power", None)
    base.pop("huber_alpha", None)
    return base


def _fit_one(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, objective: str, params: dict,
             alpha: float | None = None) -> lgb.LGBMRegressor:
    """Fit with early stopping on an inner 15% of consumers (never on the fold being scored)."""
    rng = np.random.default_rng(cfg()["seed"])
    ug = np.unique(groups)
    inner = set(rng.choice(ug, size=max(1, int(0.15 * len(ug))), replace=False))
    is_in = np.array([g in inner for g in groups])
    yt = y if alpha is not None else _to_target(y, objective)
    m = lgb.LGBMRegressor(**_lgb_params(objective, params, alpha, cols=list(X.columns)))
    m.fit(X[~is_in], yt[~is_in], eval_set=[(X[is_in], yt[is_in])],
          callbacks=[lgb.early_stopping(cfg()["model"]["early_stopping_rounds"], verbose=False)])
    return m


def _predict(m: lgb.LGBMRegressor, X: pd.DataFrame, objective: str, alpha: float | None = None) -> np.ndarray:
    p = m.predict(X, num_iteration=m.best_iteration_ or None)
    return p if alpha is not None else _from_target(p, objective)


def label_ok(df: pd.DataFrame) -> pd.Series:
    """Training rows whose label can be trusted: no impossible E > G, no export without a reading,
    no re-issued duplicate bill, and weather available for the whole bill."""
    ok = pd.Series(True, index=df.index)
    for col in ("meter_suspect", "gen_not_read", "duplicate_bill"):
        if col in df.columns:
            ok &= ~df[col].astype(bool)
    if "weather_covered" in df.columns:
        ok &= df["weather_covered"].astype(bool)
    return ok


class InstallGate:
    """Decides whether a bill falls after the solar connection (generation > 0)."""

    def __init__(self):
        self.model: lgb.LGBMClassifier | None = None
        self.use_model = False
        self.cv: dict = {}

    def fit(self, df: pd.DataFrame, folds: np.ndarray) -> InstallGate:
        keep = label_ok(df).to_numpy()
        df, folds = df[keep], folds[keep]
        y = (df[schema.TARGET] > 0).astype(int).to_numpy()
        X = _xy(df, features.GATE_FEATURES)
        rule = df["post_install_rule"].astype(int).to_numpy()
        oof = np.zeros(len(df))
        params = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
                      deterministic=True, force_row_wise=True, verbose=-1, random_state=cfg()["seed"])
        for k in np.unique(folds):
            tr, te = folds != k, folds == k
            m = lgb.LGBMClassifier(**params).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        acc_rule = float((rule == y).mean())
        acc_model = float(((oof > 0.5).astype(int) == y).mean())
        self.use_model = acc_model > acc_rule + 0.002
        self.model = lgb.LGBMClassifier(**params).fit(X, y)
        self.cv = {"rule_accuracy": round(acc_rule, 4), "model_accuracy": round(acc_model, 4),
                   "chosen": "classifier" if self.use_model else "rule"}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.use_model and self.model is not None:
            return (self.model.predict_proba(_xy(df, features.GATE_FEATURES))[:, 1] > 0.5).astype(bool)
        return df["post_install_rule"].to_numpy(bool)


def physics_bounds(df: pd.DataFrame, g: np.ndarray) -> np.ndarray:
    """Clip to [E, 1.1 x clear-sky maximum x kWp] (generation can never be below export)."""
    e = df[schema.EXPORT].to_numpy(float)
    upper = df["clear_post"].to_numpy(float) * df["kwp_clean"].to_numpy(float) * cfg()["physics"]["upper_bound_factor"]
    upper = np.maximum(upper, e * 1.05)
    return np.clip(g, e, upper)


class SoilSenseModel:
    def __init__(self, n_trials: int | None = None, bayes_settings: dict | None = None):
        m = cfg()["model"]
        self.n_trials = n_trials if n_trials is not None else (6 if fast_mode() else m["optuna_trials"])
        self.objective = "l2_log"
        self.params: dict = {}
        self.cols_full = features.feature_list(physics=True, bayes=True, baseline=True)
        self.gate = InstallGate()
        self.bayes = BayesCalibration(bayes_settings)
        self.bayes_used = True
        self.export_ratio = 0.5
        self.full: lgb.LGBMRegressor | None = None
        self.variants: dict[str, tuple[list[str], lgb.LGBMRegressor]] = {}
        self.q_lo: lgb.LGBMRegressor | None = None
        self.q_hi: lgb.LGBMRegressor | None = None
        self.cqr_q: dict[str, float] = {}
        self.cqr_q_global = 0.0
        self.cv_report: dict = {}
        self.oof: pd.DataFrame | None = None

    # ---------- training ----------
    def _train_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[label_ok(df) & (df[schema.TARGET] > 0) & (df["install_frac"] > 0)]

    def _cv_preds(self, d: pd.DataFrame, cols: list[str], objective: str, params: dict,
                  alpha: float | None = None, trial: optuna.Trial | None = None) -> np.ndarray:
        folds = splits.consumer_folds(d)
        X, y, g = _xy(d, cols), d[schema.TARGET].to_numpy(float), d[schema.ID].astype(str).to_numpy()
        oof = np.full(len(d), np.nan)
        for step, k in enumerate(np.unique(folds)):
            tr, te = folds != k, folds == k
            m = _fit_one(X[tr], y[tr], g[tr], objective, params, alpha)
            oof[te] = _predict(m, X[te], objective, alpha)
            if trial is not None:   # report the running CV error so weak settings stop early
                done = ~np.isnan(oof)
                trial.report(wape(y[done], physics_bounds(d[done], oof[done])), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return oof

    def _tune(self, d: pd.DataFrame) -> None:
        y = d[schema.TARGET].to_numpy(float)
        scores = {}
        for obj in cfg()["model"]["objectives"]:
            p = physics_bounds(d, self._cv_preds(d, self.cols_full, obj, {}))
            scores[obj] = wape(y, p)
        self.objective = min(scores, key=scores.get)

        def trial_fn(trial: optuna.Trial) -> float:
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 8, 64),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "max_bin": trial.suggest_categorical("max_bin", [63, 127, 255]),
                "monotone": trial.suggest_categorical("monotone", [False, True]),
            }
            if self.objective == "tweedie":
                params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.8)
            if self.objective == "huber":
                params["huber_alpha"] = trial.suggest_float("huber_alpha", 5.0, 80.0)
            return wape(y, physics_bounds(d, self._cv_preds(d, self.cols_full, self.objective, params, trial=trial)))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg()["seed"]),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
        study.enqueue_trial({"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 30, "colsample_bytree": 0.8,
                             "subsample": 0.8, "reg_alpha": 0.001, "reg_lambda": 1.0, "max_bin": 255,
                             "monotone": True})
        timeout = cfg()["model"].get("optuna_timeout_s")
        study.optimize(trial_fn, n_trials=self.n_trials, timeout=timeout)
        if len(study.trials) < self.n_trials:   # only possible with a timeout; the run is then not repeatable
            self.cv_report["search_stopped_by_timeout"] = True
        self.params = dict(study.best_params)
        states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
        self.cv_report["objective_cv_wape"] = {k: round(v, 4) for k, v in scores.items()}
        self.cv_report["objective"] = self.objective
        self.cv_report["optuna"] = {"trials": len(study.trials), "states": states,
                                    "best_cv_wape_used_for_selection": round(study.best_value, 4),
                                    "best_params": self.params}

    def fit(self, train: pd.DataFrame) -> SoilSenseModel:
        folds_all = splits.consumer_folds(train)
        self.gate.fit(train, folds_all)
        if cfg()["bayes"].get("enabled", True):
            self.bayes.fit(train)
            self.bayes_used = bool(self.bayes.diagnostics.get("passed"))
        else:
            self.bayes_used = False
        if not self.bayes_used:
            # the run-stopping rule: a sampler that did not converge does not feed the model
            self.cols_full = features.feature_list(physics=True, bayes=False, baseline=True)
        tr = self.bayes.transform(train) if self.bayes.mu_div else train.assign(bayes_mu=np.nan, bayes_phi=np.nan,
                                                                                 g_bayes=np.nan)
        d = self._train_rows(tr)
        e_pos = d[d[schema.EXPORT] > 0]
        self.export_ratio = float((e_pos[schema.EXPORT] / e_pos[schema.TARGET]).median())
        self._tune(d)

        X, y, g = _xy(d, self.cols_full), d[schema.TARGET].to_numpy(float), d[schema.ID].astype(str).to_numpy()
        self.full = _fit_one(X, y, g, self.objective, self.params)
        for name, sw in VARIANTS.items():
            cols = features.feature_list(physics=sw["physics"], bayes=sw["bayes"] and self.bayes_used,
                                         baseline=sw["baseline"])
            self.variants[name] = (cols, _fit_one(_xy(d, cols), y, g, self.objective, self.params))
        # LightGBM's quantile loss does not support monotone constraints; the bands inherit the floor and
        # ceiling from physics_bounds and from the monotone median instead
        qparams = {k: v for k, v in self.params.items()
                   if k not in ("tweedie_variance_power", "huber_alpha", "monotone")}
        self.q_lo = _fit_one(X, y, g, "quantile", qparams, alpha=0.10)
        self.q_hi = _fit_one(X, y, g, "quantile", qparams, alpha=0.90)

        # cross-conformal calibration on out-of-fold quantiles (Romano et al. 2019, Mondrian by circle)
        lo = self._cv_preds(d, self.cols_full, "quantile", qparams, alpha=0.10)
        hi = self._cv_preds(d, self.cols_full, "quantile", qparams, alpha=0.90)
        mid = physics_bounds(d, self._cv_preds(d, self.cols_full, self.objective, self.params))
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
        score = np.maximum(lo - y, y - hi)
        level = cfg()["model"]["coverage_target"]

        def conformal_q(s: np.ndarray) -> float:
            n = len(s)
            k = min(n, math.ceil((n + 1) * level))
            return float(np.sort(s)[k - 1]) if n else 0.0

        self.cqr_q_global = conformal_q(score)
        circle = d["circle"].astype(str).to_numpy()
        self.cqr_q = {c: conformal_q(score[circle == c]) if (circle == c).sum() >= 30 else self.cqr_q_global
                      for c in np.unique(circle)}
        q = np.array([self._q(c) for c in circle])
        inside = (y >= lo - q) & (y <= hi + q)
        raw_inside = (y >= lo) & (y <= hi)
        self.oof = pd.DataFrame({"y": y, "p50": mid, "lo": lo, "hi": hi, "circle": circle})
        self.cv_report.update({
            "gate": self.gate.cv, "export_ratio_median": round(self.export_ratio, 4),
            "train_rows_regression": int(len(d)), "train_homes_regression": int(d[schema.ID].nunique()),
            "cv_wape_M3": round(wape(y, mid), 4),
            "cqr": {"q_global_kwh": round(self.cqr_q_global, 2),
                    "q_by_circle_kwh": {k: round(v, 2) for k, v in self.cqr_q.items()},
                    "coverage_before": round(float(raw_inside.mean()), 4),
                    "coverage_after": round(float(inside.mean()), 4),
                    "coverage_after_by_circle": {c: round(float(inside[circle == c].mean()), 4)
                                                 for c in np.unique(circle)}},
            "bayes": self.bayes.diagnostics, "bayes_used_in_model": self.bayes_used,
            "features": {"full": len(self.cols_full), **{k: len(v[0]) for k, v in self.variants.items()}},
        })
        return self

    def _q(self, circle: str) -> float:
        return self.cqr_q.get(circle, self.cqr_q_global)

    # ---------- prediction ----------
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        d = self.bayes.transform(df) if self.bayes.mu_div else df.assign(bayes_mu=np.nan, bayes_phi=np.nan,
                                                                          g_bayes=np.nan)
        post = self.gate.predict(d)
        kwp, e = d["kwp_clean"].to_numpy(float), d[schema.EXPORT].to_numpy(float)
        out = pd.DataFrame(index=d.index)
        out["post_gate"] = post
        out["M0_thumb"] = cfg()["evaluation"]["thumb_rule_kwh_per_kwp_day"] * d["bill_days"] * d["install_frac"] * kwp
        out["M1_physics"] = cfg()["physics"]["default_k"] * d["phys_post"] * kwp
        m1b = np.where(e > 0, e / self.export_ratio, out["M1_physics"])
        out["M1b_export_scaled"] = np.where(post, m1b, 0.0)
        for name, (cols, model) in self.variants.items():
            raw = _predict(model, _xy(d, cols), self.objective)
            # boosting without physics has no clear-sky ceiling, only the export floor
            bounded = physics_bounds(d, raw) if "physics" in name or name.startswith("A_") else np.maximum(raw, e)
            out[name] = np.where(post, bounded, 0.0)
        g_b = d["g_bayes"].to_numpy(float)
        out["M3a_bayes_inversion"] = np.where(post & np.isfinite(g_b), physics_bounds(d, np.nan_to_num(g_b)), 0.0)
        X = _xy(d, self.cols_full)
        raw = _predict(self.full, X, self.objective)
        p50 = physics_bounds(d, raw)
        out["clipped_low"] = post & (raw < p50 - 1e-9)
        out["clipped_high"] = post & (raw > p50 + 1e-9)
        lo = np.minimum(_predict(self.q_lo, X, "quantile", 0.10), p50)
        hi = np.maximum(_predict(self.q_hi, X, "quantile", 0.90), p50)
        q = d["circle"].astype(str).map(self._q).to_numpy(float)
        lo, hi = np.maximum(lo - q, e), hi + q
        out["M3_full"] = np.where(post, p50, 0.0)
        out["p10"] = np.where(post, lo, 0.0)
        out["p50"] = out["M3_full"]
        out["p90"] = np.where(post, hi, 0.0)
        out["consumption_hat"] = d[schema.IMPORT] - d[schema.EXPORT] + out["M3_full"]
        out["self_use_hat"] = (out["M3_full"] - d[schema.EXPORT]).clip(lower=0)
        for c in ("bayes_mu", "bayes_phi", "g_bayes"):
            out[c] = d[c]
        return out

    def feature_importance(self, top: int = 15) -> list[dict]:
        imp = pd.Series(self.full.booster_.feature_importance("gain"), index=self.full.booster_.feature_name())
        imp = (imp / imp.sum()).sort_values(ascending=False)
        groups = {}
        for g, cols in features.GROUPS.items():
            groups[g] = round(float(imp[imp.index.isin(cols)].sum()), 4)
        self.cv_report["importance_by_group"] = groups
        return [{"feature": k, "gain_share": round(float(v), 4)} for k, v in imp.head(top).items()]
