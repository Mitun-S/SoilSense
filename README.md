# SoilSense

**Odisha Energy Innovation Hackathon 2027 · Team CodersnextDoor (215N-GHF0)**

Main entry: **Problem 5, Rooftop Solar Adoption** (`ps5_soilsense/`, this page).
Second entry: **Problem 4, Transformer Maintenance** (`ps4_trafolife/`, see its [README](ps4_trafolife/README.md)).

SoilSense recovers each home's hidden solar generation from its own electricity bills and weather
physics. It then tells a family what a rooftop system will really save, with an honest range, and
names the size that leaves the family best off under Odisha's 90% net-metering cap.

```
weather (NASA POWER) ─► physics per bill (pvlib) ─► Bayesian calibration (NumPyro)
bills (import, export) ─► before/after self-use ──► bill inversion (LightGBM, physics-bounded)
                                                    ─► conformal P10-P90 ─► savings, payback, right size
```

## Repository layout

| Folder | What is in it |
|---|---|
| `ps5_soilsense/src/soilsense/` | the package: data contract, cleaning, weather, physics, soiling, models, evaluation, economics |
| `ps5_soilsense/config/` | every setting and every tariff number, each with its source |
| `ps5_soilsense/tests/` | tests that run on the synthetic twin (no challenge data) |
| `ps5_soilsense/scripts/` | data download and the status-only runner for the challenge data |
| `ps5_soilsense/docs/` | architecture, validation, model card, video script |
| `ps4_trafolife/` | the Problem 4 entry, with its own README |
| `tools/` | the leak guard (pre-commit hook and CI) |

## Install (Windows, PowerShell)

```powershell
python -m pip install uv
python -m uv venv --python 3.12 .venv
python -m uv pip install --python .venv\Scripts\python.exe -r ps5_soilsense\requirements.txt
python -m uv pip install --python .venv\Scripts\python.exe -e ps5_soilsense
.\tools\install_hooks.ps1
```

Linux/macOS: the same with `.venv/bin/python`.

## Run

```powershell
cd ps5_soilsense
.\run_all.ps1 -Synthetic        # the synthetic twin: anyone can run this
.\run_all.ps1                   # the challenge data (team machines only)
```

`run_all.ps1` caches public weather, runs the tests, runs the pipeline and prints the business case.
The pipeline steps, in order:

1. **Audit.** The data is checked against eight hypotheses (aggregates only). The answers set the cleaning branches.
2. **Physics checks.** L0 tests every equation against its exact formula. L1 tests the soiling models. L2 runs our chain against PVGIS on identical sunlight. L3 is weather quality control.
3. **Cleaning.** Bill windows, installation timing, capacity, and the physics over each bill's exact days.
4. **Training.** The install gate, Bayesian calibration (NUTS; if R-hat, ESS, divergences or E-BFMI fail, its
   outputs are dropped from the model and the report says so), boosting with an Optuna search (fixed trial
   count, pruned per fold), and conformal bands by circle.
5. **Validation.** The validation homes are scored once; a second look must be forced and is recorded.
   The ladder M0 to M3 and drop-one-group checks get 90% intervals from a bootstrap over whole homes.
   Underperformance alerts compare each bill with what the weather says the panels should have made.
6. **Test estimates.** These stay on the machine. The app gets aggregates only.

Before the one real validation run, rehearse: `python scripts\safe_run.py pipeline --rehearse` scores
held-back training homes instead, so a problem with new data shows up without using the sealed split.

## Open the app

```powershell
cd ps5_soilsense
..\.venv\Scripts\python.exe -m streamlit run app/main.py
```

- **My home:** the household calculator. Size, savings, payback, cleaning advice and a one-page PDF.
- **Solar desk:** fault alerts, next month's export and how each division performs.
- **How well it works:** scores on the held-out homes and what we promised in Stage 1.
- **Limits and data:** the model card.

It shows the challenge results when this machine has them, otherwise the synthetic twin. To force the twin,
set `$env:SOILSENSE_APP_MODE = "synthetic"`. Fault alerts always use simulated homes.

## Build the deck and the note

After a pipeline run, from `ps5_soilsense` (needs PowerPoint for the deck's PDF):

```powershell
python scripts\safe_run.py deck      # build\CodersnextDoor_Stage2_P5.pdf
python scripts\safe_run.py note      # build\CodersnextDoor_Stage2_Technical_Note.pdf
```

Both read `reports/real/metrics.json` through `src/soilsense/facts.py`, so they always show the same
numbers, and a missed target is printed as missed. Add `--synthetic` to the build scripts to see the
layout without the challenge data.

## Reproduce the numbers in the technical note

| Number in the note | Where it comes from |
|---|---|
| Held-out error, ablation M0-M4, coverage, sizing agreement | `reports/<mode>/metrics.json` → `validation` |
| 90% intervals and paired comparisons | `metrics.json` → `validation.bootstrap` |
| Alert precision and recall (synthetic faults only) | `metrics.json` → `validation.alerts` |
| Physics checks L0-L3, thumb-rule error by month | `reports/physics_checks.json` |
| Second model against the first, on training homes | `reports/<mode>/challenge.json` |
| New division, last three months, dust, rupee error | `reports/<mode>/deep_checks.json` |
| Business case: ROI, IRR, payback, downside | `python -m soilsense.business` |
| Household savings table (report §11, all nine cells) | `pytest tests/test_economics.py -v` |

Seed 2027, pinned versions (`requirements.txt`), deterministic LightGBM. Two runs give the same metrics.

## Data rules we follow

- Challenge data lives outside the repository (`SOILSENSE_DATA`) and is never committed.
  `.gitignore`, a pre-commit hook and CI (`tools/leak_guard.py`) block data files, consumer ids and keys.
- Nothing from the challenge data is sent to any outside service. Only town coordinates go to
  NASA POWER and PVGIS.
- `scripts/safe_run.py` runs a step on the challenge data and prints only OK or FAILED. The full log
  stays on the machine.
- Figures and the app use aggregates over at least 20 bills or 5 homes. Consumer ids are never shown.

## Optional

Live PM2.5 for the soiling what-if: put `DATA_GOV_IN_KEY=...` in a `.env` file. That file is ignored
by git and refused by the leak guard. Without a key, configured PM scenarios are used.
