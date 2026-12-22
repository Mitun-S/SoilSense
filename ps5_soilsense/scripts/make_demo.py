"""Refresh the small demo bundle in demo/ from the synthetic run and public weather. No challenge data is read."""
import json
import shutil

from soilsense import facts, physics
from soilsense.config import PKG_ROOT, RunPaths, cfg, locations

out, paths = PKG_ROOT / "demo", RunPaths("synthetic")
out.mkdir(exist_ok=True)
y0, y1 = cfg()["weather"]["climatology_years"]
clim = {f"{t}_{y0}_{y1}_{physics.physics_tag()}": {c: [round(float(v), 4) for v in s] for c, s in physics.monthly_climatology(t).items()}
        for t in locations()["calculator_towns"]}
(out / "climatology.json").write_text(json.dumps(clim), encoding="utf-8")
for f in ("metrics.json", "challenge.json", "deep_checks.json"):
    d = json.loads((paths.reports / f).read_text(encoding="utf-8"))
    assert d.get("meta", {}).get("mode", "synthetic") == "synthetic"
    (out / f).write_text(json.dumps(d), encoding="utf-8")
shutil.copy(paths.reports.parent / "physics_checks.json", out / "physics_checks.json")
shutil.copy(PKG_ROOT / "artifacts" / "demo" / "demo_alerts.json", out / "demo_alerts.json")
(out / "twin_alerts.json").write_text(json.dumps(facts.twin_alerts()), encoding="utf-8")
print("demo bundle:", ", ".join(f"{p.name} {p.stat().st_size // 1024} KB" for p in sorted(out.iterdir())))
