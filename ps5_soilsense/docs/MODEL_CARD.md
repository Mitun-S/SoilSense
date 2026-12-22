# SoilSense model card

**What it estimates.** For a home with rooftop solar, the units its panels made in each bill period
(gross generation), with an 80% range (P10-P90). From that: the home's real consumption, how much of the
solar it used itself, and an alert when output falls well below what the weather says it should be.

**Who uses it.**
- A household deciding on a system size. They see generation, savings and payback as ranges, never as one number.
- The DISCOM solar desk. They use it to answer billing disputes, plan export by sub-division and triage underperforming systems.

**Not for.**
- Billing a consumer.
- Switching any system off.
- Judging a vendor without a site visit.

Every alert goes to a person, who decides.

## Inputs
- **Monthly bill fields:** import, export, posting date, sanctioned load, phase, voltage, meter dates, and the division and circle names.
- **Public hourly weather:** NASA POWER, fetched per town (coordinates only).
- **Tariffs, subsidy and net-metering rules:** each with its source and date (`config/tariff_2026_27.yaml`).

The generation reading is used only as the training label. It is never an input.

## How it works
1. **Physics.** Hay-Davies transposition, incidence-angle losses on beam and diffuse light, Faiman cell temperature, PVWatts DC and inverter models, and Kimber soiling with rain cleaning. This gives the energy each kWp should make over the exact days of each bill, plus a clear-sky ceiling.
2. **Bayesian calibration.** A NumPyro NUTS model learns:
   - each division's level relative to physics;
   - the share of solar a home uses itself, from its bills and from what it used before solar.

   The run checks R-hat < 1.01, ESS > 400, zero divergences and E-BFMI > 0.3. If any check fails, these features are dropped and the report says so.
3. **Bill inversion.** Gradient boosting (LightGBM) with a fixed-count Optuna search and grouped cross-validation by home. The estimate is kept between the exported units and 1.1 × clear-sky × kWp.
4. **Ranges.** Quantile models, widened by conformal calibration per circle (Romano et al., 2019) to hit 80% coverage on homes the model has not seen.
5. **Alerts.** A home goes on *watch* when one bill's output per unit of expected sunlight is 25% below its own earlier level. It becomes an *alert* after two such bills in a row. A home with no earlier bill is not judged, so a fault present from day one is not caught this way. Zero readings (missed reads) and meter faults are reported separately.

## How it was checked
- **Physics, against fixed references:**
  - L0: every equation matches its exact formula.
  - L1: the soiling models.
  - L2: the same sunlight run through PVGIS gives a result within ±5%.
  - L3: weather quality control.
- **The model, on held-out homes:**
  - A validation split of homes, scored once. A second look must be forced and is recorded.
  - A ladder of models from the thumb rule (M0) to the full model (M3), plus drop-one-group checks.
  - 90% intervals from a bootstrap over whole homes.
  - Errors by circle, system size, phase, month, capacity source and months since installation.
- **Alerts:** checked against faults injected into a synthetic twin that has the same schema as the bills. On the challenge data we report only how many homes are flagged.
- **Reproducibility:** fixed seed, pinned versions, deterministic LightGBM and a fixed trial count. Two runs give the same metrics file.

## Known limits
- **Weather is per town, not per roof.** Shading, orientation and tilt of each roof are unknown. The per-home level absorbs some of this, but a newly shaded roof looks like a fault.
- **NASA POWER sunlight runs below PVGIS (ERA5) in Odisha.** The calibration is learned from metered bills, so the level follows the meters, not the satellite.
- **The input groups overlap.** On the synthetic twin, the Bayesian layer lowered error only slightly beyond bills, baseline and physics, and the gain was within noise. We keep it for the division levels and self-use shares it explains, not for accuracy.
- **Alerts favour precision over recall.** On the twin they raised few false alarms but missed about half of the injected faults within the months available.
- **Capacity is sometimes unrecorded.** It is then taken from the sanctioned load or inferred from peak export; errors are larger for these homes (reported as a segment).
- **No accounts yet.** Role-based access and an audit log, promised in Stage 1, are not built. They are needed before the desk shows real homes.
- **The first bill after installation is partial.** Its error is higher and is reported separately.
- **Savings follow the tariff order in force.** A tariff or net-metering change (for example, the draft feed-in tariff of 03.08.2026) changes the advice; the settings file carries its version and date.

## Data protection
- The challenge data stays on team machines, outside the repository. Real runs print only OK or FAILED; logs stay local.
- `.gitignore`, a pre-commit hook and CI refuse data files, consumer ids, keys and large files.
- No bill data goes to any outside service. Only town coordinates go to NASA POWER and PVGIS.
- The app shows aggregates over at least 20 bills or 5 homes, plus synthetic demo homes. Consumer ids are never shown.

## Two models
The first model learns generation directly. The second learns only the solar a home used itself and adds the exported units back. The second is used only if it met the fixed rule in `docs/VALIDATION.md`; the results page of the app says which one is in use.
