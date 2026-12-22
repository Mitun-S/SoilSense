"""Refresh the small demo bundle in demo/ from the synthetic run and public weather. No challenge data is read.

Office names in the simulated homes are swapped for plain place names, so the bundle can be shown publicly."""
import json
import shutil

from soilsense import facts, geo, physics
from soilsense.config import PKG_ROOT, RunPaths, cfg, locations

out, paths = PKG_ROOT / "demo", RunPaths("synthetic")
out.mkdir(exist_ok=True)
y0, y1 = cfg()["weather"]["climatology_years"]
clim = {f"{t}_{y0}_{y1}_{physics.physics_tag()}": {c: [round(float(v), 4) for v in s] for c, s in physics.monthly_climatology(t).items()}
        for t in locations()["calculator_towns"]}
(out / "climatology.json").write_text(json.dumps(clim), encoding="utf-8")
metrics = json.loads((paths.reports / "metrics.json").read_text(encoding="utf-8"))
assert metrics["meta"]["mode"] == "synthetic"
divisions = sorted(metrics["bayes"]["mu_div"])
place = {d: geo.match_town(d)[0].replace("_", " ").title() for d in divisions}
names = {d: f"{place[d]} {[x for x in divisions if place[x] == place[d]].index(d) + 1}" if list(place.values()).count(place[d]) > 1 else place[d]
         for d in divisions}
subs, n = {}, {}
for r in sorted(metrics["export_forecast"]["by_sub_division"], key=lambda r: r["sub_division"]):
    n["i"] = n.get("i", 0) + 1
    subs[r["sub_division"]] = f"Area {n['i']}"
circles = {r["segment"]: f"Circle {i + 1}" for i, r in enumerate(metrics["validation"]["segments"]["circle"])}


def plain(x):
    if isinstance(x, dict):
        return {names.get(k, circles.get(k, k)): plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    return names.get(x, subs.get(x, circles.get(x, x))) if isinstance(x, str) else x


keep = {"H2_export_vs_generation": metrics["audit"]["H2_export_vs_generation"], **{k: metrics["audit"][k] for k in ("H1_install", "H4_capacity", "H7_billing")}}
(out / "metrics.json").write_text(json.dumps({**plain(metrics), "audit": keep}), encoding="utf-8")
for src, name in ((paths.reports / "challenge.json", "challenge.json"), (paths.reports / "deep_checks.json", "deep_checks.json"),
                  (PKG_ROOT / "artifacts" / "demo" / "demo_alerts.json", "demo_alerts.json")):
    (out / name).write_text(json.dumps(plain(json.loads(src.read_text(encoding="utf-8")))), encoding="utf-8")
shutil.copy(paths.reports.parent / "physics_checks.json", out / "physics_checks.json")
(out / "twin_alerts.json").write_text(json.dumps(facts.twin_alerts()), encoding="utf-8")
print("demo bundle:", ", ".join(f"{p.name} {p.stat().st_size // 1024} KB" for p in sorted(out.iterdir())))
