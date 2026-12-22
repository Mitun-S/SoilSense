# How SoilSense fits together

```
 monthly bills ──► audit ──► cleaning ─────────────┐
 (I, E, dates,     (counts    bill days, install    │
  load, division)   only)     day, capacity         ▼
                                              one row per bill ──► features ──► install gate
 NASA POWER ──► weather QC ──► physics ──────────►  ▲                              │
 (hourly, 24     (closure,      kWh per kW over the │                              ▼
  towns)          gaps)         bill's exact days   │        Bayesian calibration ──► bill inversion
                                                    │        (division level,        (G, inside E and
 OERC, MNRE rules ──► savings engine ◄──────────────┘         self-use share)         clear-sky limits)
 (one dated file)        size, ₹, payback                                              │
                              │                                                        ▼
                              └──────────► app, deck, note ◄── facts.py ◄── P10–P90 ranges, evaluation
```

I = imported units, E = exported, G = generated. Use follows from C = I − E + G.

| Step | Module | Why it is its own step |
|---|---|---|
| Audit | `audit.py` | Its findings switch the cleaning rules, so nobody has to look at rows |
| Cleaning | `clean.py`, `geo.py` | Bill period, install day, capacity and town |
| Physics | `weather.py`, `physics.py`, `soiling.py` | No training; checked against formulas and PVGIS |
| Calibration | `bayes.py` | Must pass convergence checks or it is dropped |
| Inversion | `models.py` | First model, its ladder of simpler models, ranges |
| Second model | `challenger.py` | Learns only the solar used at home; replaces the first only by a fixed rule |
| Scoring | `evaluate.py`, `deep_checks.py` | Sealed homes once per model; harder tests on training homes |
| Money | `economics.py`, `business.py` | Slabs, 90% cap, subsidy, payback, business case |
| Output | `facts.py`, `app/`, `scripts/` | One source of numbers for app, deck and note |

## Choices we would defend

- **Physics first, learning second.** 770 homes and a few months of solar bills are too little to learn the monsoon from. Physics gives the shape of the year; bills give the level.
- **Learn the unknown part only.** Export is on every bill, so the second model estimates just the solar used at home and adds it back.
- **Limits instead of trust.** No estimate can fall below the units exported or go above a cloudless month.
- **Homes, not bills, are split.** A home's bills look alike. Splitting by bill would flatter the score.
- **Alerts use weather, not the model.** A fault lowers export too, so an estimate built on export would hide the fault.
- **Rules in one dated file.** `config/tariff_2026_27.yaml` holds slabs, cap and subsidy with their sources.

## Moving to another DISCOM

Its monthly billing export must have: consumer number, bill date, import, export, sanctioned load, division, meter dates. Column names map in `schema.py`; towns go in `config/locations.yaml`. Then `run_all.ps1` refits the levels on its own meters.
