"""Hierarchical Bayesian bill calibration (S6), fitted with NUTS in NumPyro.

Level model:  log G = log(physics x kWp) + log mu_division + gamma_capacity_source + noise
Self-use:     logit(phi) = alpha_division + X beta,  phi = (G - E) / G
Both use Student-t(4) likelihoods so that meter and reading errors do not drag the fit.
The posterior gives every division a performance level and every bill an expected self-use share,
so a home with only import and export can be inverted: G = E / (1 - phi).
Checks that stop the layer if they fail: R-hat < 1.01, effective sample size > 400, no divergences.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
from numpyro.diagnostics import summary  # noqa: E402
from numpyro.infer import MCMC, NUTS, Predictive  # noqa: E402

from . import schema  # noqa: E402
from .config import cfg  # noqa: E402

numpyro.set_host_device_count(1)


def _level_model(offset, div_idx, src_idx, n_div, n_src, y=None):
    log_mu0 = numpyro.sample("log_mu0", dist.Normal(jnp.log(0.92), 0.10))
    sigma_div = numpyro.sample("sigma_div", dist.HalfNormal(0.10))
    with numpyro.plate("div", n_div):
        z_div = numpyro.sample("z_div", dist.Normal(0.0, 1.0))
    log_mu_div = numpyro.deterministic("log_mu_div", log_mu0 + sigma_div * z_div)
    # capacity-source offset: recorded kWp vs sanctioned load vs inferred (absorbs capacity errors)
    with numpyro.plate("src", n_src):
        gamma = numpyro.sample("gamma_src", dist.Normal(0.0, 0.2))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.30))
    with numpyro.plate("obs", offset.shape[0]):
        numpyro.sample("y", dist.StudentT(4.0, offset + log_mu_div[div_idx] + gamma[src_idx], sigma), obs=y)


def _phi_model(X, div_idx, n_div, y=None):
    a0 = numpyro.sample("a0", dist.Normal(0.0, 1.0))
    sigma_a = numpyro.sample("sigma_a", dist.HalfNormal(0.7))
    with numpyro.plate("div", n_div):
        z_a = numpyro.sample("z_a", dist.Normal(0.0, 1.0))
    alpha = numpyro.deterministic("alpha_div", a0 + sigma_a * z_a)
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([X.shape[1]]).to_event(1))
    sigma = numpyro.sample("sigma_phi", dist.HalfNormal(1.0))
    with numpyro.plate("obs", X.shape[0]):
        numpyro.sample("y", dist.StudentT(4.0, alpha[div_idx] + X @ beta, sigma), obs=y)


def phi_design(df: pd.DataFrame) -> np.ndarray:
    """Self-use covariates available for any bill: use vs expected solar, season, size, baseline known."""
    ratio = np.log(df["base_over_phys"].astype(float).clip(0.05, 20)).fillna(0.0)
    known = df["base_known"].astype(float)
    m = df["bill_month"].astype(float)
    return np.column_stack([
        ratio * known, 1 - known, np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12),
        np.log(df["kwp_clean"].astype(float).clip(0.5, 15)),
    ]).astype(np.float32)


def _ebfmi(energy: np.ndarray) -> float:
    """Energy Bayesian fraction of missing information per chain (min over chains); below 0.3 is a warning."""
    e = np.atleast_2d(energy)
    vals = [float(np.sum(np.diff(c) ** 2) / np.sum((c - c.mean()) ** 2)) for c in e if np.var(c) > 0]
    return min(vals) if vals else float("nan")


def _run(model, seed: int, settings: dict, **data) -> tuple[MCMC, dict]:
    b = {**cfg()["bayes"], **settings}
    kernel = NUTS(model, target_accept_prob=b["target_accept"], max_tree_depth=b["max_tree_depth"])
    mcmc = MCMC(kernel, num_warmup=b["warmup"], num_samples=b["draws"], num_chains=b["chains"],
                chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging", "energy"), **data)
    samples = mcmc.get_samples(group_by_chain=True)
    s = summary(samples, group_by_chain=True)
    rhat = max(float(np.nanmax(np.atleast_1d(v["r_hat"]))) for v in s.values())
    ess = min(float(np.nanmin(np.atleast_1d(v["n_eff"]))) for v in s.values())
    extra = mcmc.get_extra_fields(group_by_chain=True)
    div = int(np.asarray(extra["diverging"]).sum())
    bfmi = _ebfmi(np.asarray(extra["energy"]))
    diag = {"chains": b["chains"], "warmup": b["warmup"], "draws": b["draws"],
            "rhat_max": round(rhat, 4), "ess_min": round(ess, 1), "divergences": div, "ebfmi_min": round(bfmi, 3),
            "passed": bool(rhat < b["rhat_max"] and ess > b["ess_min"] and div == 0 and bfmi > 0.3)}
    return mcmc, diag


def _interval_coverage(draws: np.ndarray, y: np.ndarray, level: float = 0.8) -> float:
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return float(np.mean((y >= lo) & (y <= hi)))


class BayesCalibration:
    def __init__(self, settings: dict | None = None):
        self.settings = settings or {}
        self.mu_div: dict[str, float] = {}
        self.mu_div_sd: dict[str, float] = {}
        self.mu0 = 0.92
        self.alpha_div: dict[str, float] = {}
        self.a0 = 0.0
        self.beta = np.zeros(5)
        self.sigma_k = 0.1
        self.gamma_src: dict[str, float] = {}
        self.mu_div_ci90: dict[str, list[float]] = {}
        self.diagnostics: dict = {}

    def fit(self, train: pd.DataFrame) -> BayesCalibration:
        seed = cfg()["seed"]
        d = train[(train[schema.TARGET] > 0) & (train["phys_post"] > 1) & (train["install_frac"] > 0.5)].copy()
        from .models import label_ok
        d = d[label_ok(d)]
        divs = sorted(d["division"].astype(str).unique())
        dmap = {k: j for j, k in enumerate(divs)}
        srcs = sorted(d["kwp_source"].astype(str).unique())
        smap = {k: j for j, k in enumerate(srcs)}
        offset = np.log(d["phys_post"] * d["kwp_clean"]).to_numpy(np.float32)
        y = np.log(d[schema.TARGET]).to_numpy(np.float32)
        level_data = dict(offset=jnp.asarray(offset),
                          div_idx=jnp.asarray(d["division"].astype(str).map(dmap).to_numpy()),
                          src_idx=jnp.asarray(d["kwp_source"].astype(str).map(smap).to_numpy()),
                          n_div=len(divs), n_src=len(srcs))
        # prior predictive: before seeing bills, do the priors give believable performance levels?
        prior = Predictive(_level_model, num_samples=500)(jax.random.PRNGKey(seed + 7), **level_data)
        ratio = np.exp(np.asarray(prior["y"]) - offset[None, :])
        prior_ok = float(np.mean((ratio > 0.3) & (ratio < 1.5)))
        mcmc, diag_a = _run(_level_model, seed, self.settings, y=jnp.asarray(y), **level_data)
        post = mcmc.get_samples()
        # posterior predictive: do 80% intervals of replicated bills hold about 80% of the real ones?
        rep = Predictive(_level_model, posterior_samples=post)(jax.random.PRNGKey(seed + 8), **level_data)
        diag_a["prior_predictive_plausible_share"] = round(prior_ok, 4)
        diag_a["posterior_predictive_80pct_coverage"] = round(_interval_coverage(np.asarray(rep["y"]), y), 4)
        mu = np.exp(np.asarray(post["log_mu_div"]))
        self.mu_div = {k: float(mu[:, j].mean()) for k, j in dmap.items()}
        self.mu_div_sd = {k: float(mu[:, j].std()) for k, j in dmap.items()}
        self.mu_div_ci90 = {k: [float(np.quantile(mu[:, j], 0.05)), float(np.quantile(mu[:, j], 0.95))]
                            for k, j in dmap.items()}
        self.mu0 = float(np.exp(np.asarray(post["log_mu0"])).mean())
        self.sigma_k = float(np.asarray(post["sigma"]).mean())
        g = np.asarray(post["gamma_src"]).mean(axis=0)
        self.gamma_src = {k: float(g[j]) for k, j in smap.items()}

        p = d[d[schema.EXPORT] >= 0].copy()
        phi = ((p[schema.TARGET] - p[schema.EXPORT]) / p[schema.TARGET]).clip(0.02, 0.98)
        X = phi_design(p)
        phi_data = dict(X=jnp.asarray(X), div_idx=jnp.asarray(p["division"].astype(str).map(dmap).to_numpy()),
                        n_div=len(divs))
        y_phi = np.log(phi / (1 - phi)).to_numpy(np.float32)
        mcmc_b, diag_b = _run(_phi_model, seed + 1, self.settings, y=jnp.asarray(y_phi), **phi_data)
        pb = mcmc_b.get_samples()
        rep_b = Predictive(_phi_model, posterior_samples=pb)(jax.random.PRNGKey(seed + 9), **phi_data)
        diag_b["posterior_predictive_80pct_coverage"] = round(_interval_coverage(np.asarray(rep_b["y"]), y_phi), 4)
        alpha = np.asarray(pb["alpha_div"]).mean(axis=0)
        self.alpha_div = {k: float(alpha[j]) for k, j in dmap.items()}
        self.a0 = float(np.asarray(pb["a0"]).mean())
        self.beta = np.asarray(pb["beta"]).mean(axis=0)
        self.diagnostics = {
            "level_model": diag_a, "self_use_model": diag_b,
            "passed": bool(diag_a["passed"] and diag_b["passed"]),
            "rows": int(len(d)), "homes": int(d[schema.ID].nunique()), "divisions": len(divs),
            "mu0": round(self.mu0, 4), "sigma_k": round(self.sigma_k, 4),
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        div = out["division"].astype(str)
        src = out["kwp_source"].astype(str).map(self.gamma_src).fillna(0.0).astype(float)
        out["bayes_mu"] = div.map(self.mu_div).fillna(self.mu0).astype(float) * np.exp(src)
        alpha = div.map(self.alpha_div).fillna(self.a0).astype(float).to_numpy()
        z = alpha + phi_design(out) @ self.beta
        out["bayes_phi"] = 1 / (1 + np.exp(-z))
        level = out["bayes_mu"] * out["phys_post"] * out["kwp_clean"]
        inv = out[schema.EXPORT] / (1 - out["bayes_phi"]).clip(lower=0.05)
        out["g_bayes"] = np.where(out[schema.EXPORT] > 0, inv, level)
        out.loc[out["install_frac"] <= 0, "g_bayes"] = 0.0
        return out

    def to_dict(self) -> dict:
        return {"mu_div": self.mu_div, "mu_div_sd": self.mu_div_sd, "mu_div_ci90": self.mu_div_ci90, "mu0": self.mu0, "alpha_div": self.alpha_div,
                "a0": self.a0, "beta": [float(b) for b in self.beta], "sigma_k": self.sigma_k,
                "gamma_src": self.gamma_src,
                "diagnostics": self.diagnostics}
