"""One command: link, build the panel, choose the model on training months, score April-May, rank the candidates.

    python -m trafolife.run --twin       simulated records, anyone can run it
    python -m trafolife.run              challenge records from TRAFOLIFE_DATA (team machines only)

Writes reports/<mode>/metrics.json (counts and scores only) and predictions/<mode>/ranking.csv (stays on the machine).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import core, thermal, twin
from .core import CFG, ROOT


def build(units, past, start, end, text, links, asset) -> pd.DataFrame:
    X = core.features(units, past, start).join(text.transform(units, past, start))
    row = links.set_index("unit")["row"].reindex(units).fillna(-1).astype(int).to_numpy()
    h = core.heat(asset["peak"], str(start.date()), str(end.date()))
    A = pd.concat([asset[["peak", "rating"]], h], axis=1)
    for c in A.columns:
        v = A[c].to_numpy(float)
        X[c] = np.where(row >= 0, v[np.clip(row, 0, None)], np.median(v))
    X["linked"] = (row >= 0).astype(float)
    return X


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", action="store_true")
    a = ap.parse_args()
    mode = "twin" if a.twin else "real"
    folder = twin.write(ROOT / "artifacts" / "twin") if a.twin else core.data_dir()
    iec = thermal.verify()
    assert iec["passed"]
    tr, va = core.records(folder, "train"), core.records(folder, "val")
    cand = pd.read_parquet(folder / "test" / "prediction_candidates.parquet")
    cand = cand[cand["dt_maint_id"].notna()].reset_index(drop=True)
    cand["unit"] = cand["dt_maint_id"].astype(str)
    master = pd.read_parquet(folder / "reference" / "dt_master.parquet").reset_index(drop=True)
    loading = pd.read_parquet(folder / "reference" / "dt_peak_loading_2026_05.parquet")
    asset = core.peaks(master, loading).assign(rating=np.log(master["rating_kva"].clip(lower=10)))
    left_out = tr.attrs["left_out"] + va.attrs["left_out"]
    tr.attrs, va.attrs = {}, {}
    every = pd.concat([tr, va])
    place = every.groupby("unit")["place"].agg(lambda s: s.value_counts().index[0])
    ids = sorted(set(every["unit"]) | set(cand["unit"]))
    links = core.link(pd.DataFrame({"unit": ids, "place": place.reindex(ids).fillna("")}), master)
    linked = float((links["row"] >= 0).mean())

    v0, v1 = pd.Timestamp(CFG["validation"]["start"]), pd.Timestamp(CFG["validation"]["end"]) + pd.Timedelta(hours=23)
    # panel: earlier two-month windows inside the training records; the last ones choose the model
    starts = [v0 - pd.DateOffset(months=k) for k in range(2, 2 + CFG["model"]["origins"])][::-1]
    starts = [s for s in starts if (tr["date"] < s).any()]
    text = core.NoteText().fit(tr["note"])
    panel = []
    for s in starts:
        e = s + pd.DateOffset(months=2) - pd.Timedelta(hours=1)
        u, y = core.window(tr, s, e)
        if len(u) >= 10:
            panel.append((s, build(u, tr, s, min(e, v0 - pd.Timedelta(hours=1)), text, links, asset), y))
    if sum(p[2].sum() for p in panel) < 3:
        raise ValueError("too few breakdowns before April to fit a model")
    use_heat = linked >= 0.3
    blocks = ("history", "notes", "heat") if use_heat else ("history", "notes")

    def rolling(kind, C, bl) -> float:
        """Fit on earlier windows that have ended, score the next; average precision over all scored units."""
        ys, ss = [], []
        for i, (s, X, y) in enumerate(panel):
            before = [p for p in panel[:i] if p[0] + pd.DateOffset(months=2) <= s]
            if not before or sum(p[2].sum() for p in before) < 2:
                continue
            c = core.columns(X, bl)
            z = core.fit_score(kind, C, pd.concat([p[1] for p in before])[c], np.concatenate([p[2] for p in before]), X[c])
            ys.append(y)
            ss.append(pd.Series(z).rank(pct=True).to_numpy())
        y = np.concatenate(ys) if ys else np.zeros(1, int)
        return core.average_precision(y, np.concatenate(ss)) if y.sum() else float("nan")

    options = [("logistic", c) for c in CFG["model"]["C"]] + [("trees", 0.0)]
    tuned = {o: rolling(*o, blocks) for o in options}
    best = max(options, key=lambda o: (-1 if np.isnan(tuned[o]) else tuned[o], -options.index(o)))
    if all(np.isnan(v) for v in tuned.values()):
        best = ("logistic", 0.03)              # not enough earlier breakdowns to choose: the strongly regularised default

    XT, yT = pd.concat([p[1] for p in panel]), np.concatenate([p[2] for p in panel])
    uv, yv = core.window(va, v0, v1)
    XV = build(uv, tr, v0, v1, text, links, asset)
    share = CFG["top_share"]

    def score(bl):
        c = core.columns(XT, bl)
        return core.fit_score(*best, XT[c], yT, XV[c])

    ours = score(blocks)
    base = {"Random": np.zeros(len(uv)), "Latest repair or breakdown first": (XV["days_since_corrective"] + XV["days_since_breakdown"]).to_numpy(),
            "Most records first": XV[["n_breakdown", "n_corrective", "n_preventive"]].sum(axis=1).to_numpy()}
    if linked > 0:
        base["Highest May load first"] = np.where(XV["linked"] > 0, XV["peak"], -1.0)
    rows = [{"name": n, "recall": round(core.recall_at(yv, s, share), 3), "ap": round(core.average_precision(yv, s), 3), **core.interval(yv, s, share)} for n, s in base.items()]
    strongest = max(rows, key=lambda r: r["recall"])["name"]
    me = {"name": "TrafoLife", "recall": round(core.recall_at(yv, ours, share), 3), "ap": round(core.average_precision(yv, ours), 3),
          **core.interval(yv, ours, share, base[strongest])}
    abl = [{"name": " + ".join(b), "recall": round(core.recall_at(yv, score(b), share), 3), "ap": round(core.average_precision(yv, score(b)), 3)}
           for b in ([("history",), ("notes",), ("heat",)] if use_heat else [("history",), ("notes",)])]
    curve = [{"share": q, "ours": round(core.recall_at(yv, ours, q), 3), "best_simple": round(core.recall_at(yv, base[strongest], q), 3)} for q in (0.05, 0.1, 0.2, 0.3, 0.5)]
    known = XV["seen_before"].to_numpy() > 0

    # final ranking: refit with April-May added, records up to the end of May
    t0, t1 = pd.Timestamp(cand["window_start"].min()), pd.Timestamp(cand["window_end"].max())
    allrec = pd.concat([tr, va]).sort_values("date").reset_index(drop=True)
    XF, yF = pd.concat([XT, XV]), np.concatenate([yT, yv])
    XC = build(list(cand["unit"]), allrec, t0, min(t1, pd.Timestamp("2026-09-30")), text, links, asset)
    c = core.columns(XF, blocks)
    z = core.fit_score(*best, XF[c], yF, XC[c])
    rank = pd.DataFrame({"dt_maint_id": cand["dt_maint_id"].to_numpy(), "score": z})
    if best[0] == "logistic":
        m = core.make_model(*best).fit(XF[c], yF)
        part = m[0].transform(XC[c]) * m[1].coef_[0]
        rank["main_reason"] = [c[i] for i in part.argmax(axis=1)]
    rank = rank.sort_values("score", ascending=False).reset_index(drop=True)
    rank.insert(0, "rank", rank.index + 1)
    pred, rep = ROOT / "predictions" / mode, ROOT / "reports" / mode
    pred.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    rank.to_csv(pred / "ranking.csv", index=False)

    out = {"mode": mode, "iec": iec, "records": {"train": len(tr), "val": len(va)}, "records_left_out": left_out, "breakdowns": {"train": int((tr["kind"] == "breakdown").sum()), "val": int((va["kind"] == "breakdown").sum())},
           "linked_share": round(linked, 3), "link_methods": links["how"].value_counts().to_dict(), "assets": len(master), "assets_with_load": round(float(asset["peak_known"].mean()), 3),
           "heat_used": use_heat, "val_units": len(uv), "val_units_broken": int(yv.sum()), "val_units_seen_before": round(float(known.mean()), 3),
           "candidates": len(cand), "candidates_seen_before": round(float(XC["seen_before"].mean()), 3), "panel": {"windows": len(panel), "rows": len(yT), "breakdowns": int(yT.sum())},
           "chosen": {"kind": best[0], "C": best[1]}, "top_share": share, "top_units": max(1, int(round(share * len(uv)))), "ours": me, "baselines": rows, "strongest_baseline": strongest,
           "ablation": abl, "curve": curve, "beats_all": bool(me["recall"] > max(r["recall"] for r in rows)), "clear": bool(me["better_in"] >= 0.95),
           "heat_example": {str(p): round(float(v), 2) for p, v in zip((1.0, 1.2, 1.4), core.heat(pd.Series([1.0, 1.2, 1.4]), "2026-04-01", "2026-05-31")["ageing"])}}
    (rep / "metrics.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"done: {mode}, reports/{mode}/metrics.json")
    if a.twin:
        print(json.dumps({k: out[k] for k in ("linked_share", "val_units", "val_units_broken", "chosen", "ours", "baselines", "ablation", "beats_all", "clear", "heat_example")}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
