"""Charts for the deck, note and app. Inputs are aggregate metrics only."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEAL, AMBER, SLATE, RED, GREY, SKY = "#0F766E", "#F59E0B", "#334155", "#DC2626", "#94A3B8", "#0EA5E9"
LABELS = {
    "M0_thumb": "M0 Thumb rule (4 kWh/kWp/day)",
    "M1_physics": "M1 Physics only",
    "M1b_export_scaled": "M1b Export scaled",
    "M2_boost_bills_only": "M2 Boosting, bill fields only",
    "M2b_plus_baseline": "M2b + before/after self-use",
    "M2c_plus_physics": "M2c + physics per bill",
    "M3a_bayes_inversion": "M3a Bayesian inversion alone",
    "M3_full": "M3 SoilSense (full)",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": SLATE, "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": SLATE,
        "axes.titleweight": "bold", "axes.titlesize": 13, "figure.dpi": 100,
    })


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def ablation(metrics: dict, out: Path) -> Path:
    """The ladder with 90% bootstrap intervals (whole homes resampled)."""
    _style()
    ab = metrics["ablation"]
    ci = metrics.get("bootstrap", {}).get("wape_ci90", {})
    names = [m for m in LABELS if m in ab]
    vals = np.array([100 * (ab[m]["wape_post_install"] or np.nan) for m in names])
    lo = np.array([100 * ci[m][0] if m in ci else v for m, v in zip(names, vals)])
    hi = np.array([100 * ci[m][1] if m in ci else v for m, v in zip(names, vals)])
    colors = [TEAL if m == "M3_full" else (AMBER if m == "M0_thumb" else GREY) for m in names]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, vals, color=colors)
    ax.errorbar(vals, ypos, xerr=[vals - lo, hi - vals], fmt="none", ecolor=SLATE, capsize=3, lw=1)
    for y_, v, h in zip(ypos, vals, hi):
        ax.text(h + 0.6, y_, f"{v:.1f}%", va="center", color=SLATE)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABELS[m] for m in names])
    ax.set_xlabel("Monthly generation error on held-out homes (WAPE, %, 90% interval; lower is better)")
    ax.set_title("Error on held-out homes, model by model")
    ax.set_xlim(0, np.nanmax(hi) * 1.15)
    return _save(fig, out, "ablation")


def importance_groups(groups: dict, out: Path) -> Path:
    _style()
    names = {"bills": "Bill fields", "baseline": "Before/after self-use", "physics": "Weather physics",
             "bayes": "Bayesian calibration"}
    keys = [k for k in names if k in groups]
    vals = [100 * groups[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.barh([names[k] for k in keys][::-1], vals[::-1], color=[GREY, SKY, TEAL, AMBER][:len(keys)][::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.8, i, f"{v:.0f}%", va="center", color=SLATE)
    ax.set_xlabel("Share of model gain, %")
    ax.set_title("Where the estimate comes from")
    ax.set_xlim(0, max(vals) * 1.2 if vals else 1)
    return _save(fig, out, "importance_groups")


def monthly(metrics: dict, out: Path) -> Path:
    _style()
    rows = metrics["monthly"]
    fig, ax = plt.subplots(figsize=(8, 4))
    if rows:
        x = [MONTHS[r["month"] - 1] for r in rows]
        for k, c in (("M0_thumb", AMBER), ("M1_physics", GREY), ("M1b_export_scaled", SKY), ("M3_full", TEAL)):
            ax.plot(x, [100 * (r[k] or np.nan) for r in rows], marker="o", color=c, lw=2.2, label=LABELS[k])
    ax.set_ylabel("WAPE, %")
    ax.set_title("Error by bill month (held-out homes)")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, out, "monthly_error")


def reliability(metrics: dict, out: Path) -> Path:
    _style()
    rel = metrics["intervals_M4"]["reliability"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    ax.plot(rel["nominal"], rel["observed"], marker="o", color=TEAL, lw=2.4, ms=9)
    for n, o in zip(rel["nominal"], rel["observed"]):
        ax.annotate(f"{100 * o:.0f}%", (n, o), textcoords="offset points", xytext=(8, -12), color=SLATE)
    ax.set_xlabel("Promised share below the quantile")
    ax.set_ylabel("Observed share")
    picp = metrics["intervals_M4"]["picp_p10_p90"]
    ax.set_title(f"P10-P90 range holds {100 * picp:.0f}% of bills (target 80%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return _save(fig, out, "reliability")


def calibration(metrics: dict, out: Path) -> Path:
    _style()
    rows = metrics["calibration_deciles"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    if rows:
        p = [r["pred_mean"] for r in rows]
        a = [r["actual_mean"] for r in rows]
        lim = max(max(p), max(a)) * 1.1
        ax.plot([0, lim], [0, lim], color=GREY, ls="--", lw=1)
        ax.plot(p, a, marker="s", color=TEAL, lw=2.2)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    ax.set_xlabel("Estimated kWh per bill (decile mean)")
    ax.set_ylabel("Metered kWh per bill (decile mean)")
    ax.set_title("Estimated vs metered units, by decile")
    return _save(fig, out, "calibration")


def segments(metrics: dict, out: Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in ((axes[0], "circle", "By circle"), (axes[1], "capacity_band", "By system size")):
        rows = metrics["segments"].get(key, [])
        labels = [r["segment"].replace("Electrical Circle", "EC").replace(",", " ")[:22] for r in rows]
        x = np.arange(len(rows))
        ax.bar(x - 0.2, [100 * (r["M0_thumb"] or 0) for r in rows], 0.4, color=AMBER, label="Thumb rule")
        ax.bar(x + 0.2, [100 * (r["M3_full"] or 0) for r in rows], 0.4, color=TEAL, label="SoilSense")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_title(title)
        ax.set_ylabel("WAPE, %")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.97))
    return _save(fig, out, "segments")


def importance(items: list[dict], out: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    names = [i["feature"] for i in items][::-1]
    vals = [100 * i["gain_share"] for i in items][::-1]
    ax.barh(names, vals, color=TEAL)
    ax.set_xlabel("Share of total gain, %")
    ax.set_title("What the bill inversion relies on")
    return _save(fig, out, "importance")


def thumb_rule(physics_checks: dict, out: Path) -> Path:
    """Public-data chart: Bhubaneswar monthly yield across weather years vs the thumb rule."""
    _style()
    rows = physics_checks["thumb_rule_by_month_bhubaneswar"]
    x = np.arange(12)
    p10 = [r["p10"] for r in rows]
    p50 = [r["p50"] for r in rows]
    p90 = [r["p90"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(x, p10, p90, color=TEAL, alpha=0.18, label="P10-P90 across weather years")
    ax.plot(x, p50, color=TEAL, lw=2.6, marker="o", label="Physics P50 (NASA POWER, pvlib)")
    ax.axhline(4.0, color=AMBER, lw=2.2, ls="--", label="Thumb rule: 4 kWh/kWp/day")
    top = max(p90) + 0.35
    ax.text(-0.45, top + 0.17, "Thumb-rule over-promise vs physics P50:", fontsize=8, color=SLATE)
    for i, r in enumerate(rows):
        ax.text(i, top, f"{100 * r['thumb_error']:+.0f}%", ha="center", fontsize=9, fontweight="bold",
                color=RED if abs(r["thumb_error"]) > 0.15 else SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS)
    ax.set_ylabel("kWh per kWp per day")
    ax.set_title("Bhubaneswar: the flat promise is wrong every monsoon")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_ylim(min(p10) - 0.4, max(p90) + 0.75)
    return _save(fig, out, "thumb_rule")


def all_figures(metrics: dict, importance_items: list[dict], physics_checks: dict, out: Path,
                groups: dict | None = None) -> list[Path]:
    made = [ablation(metrics, out), monthly(metrics, out), reliability(metrics, out), calibration(metrics, out),
            segments(metrics, out), importance(importance_items, out)]
    if groups:
        made.append(importance_groups(groups, out))
    if physics_checks.get("thumb_rule_by_month_bhubaneswar"):
        made.append(thumb_rule(physics_checks, out))
    return made
