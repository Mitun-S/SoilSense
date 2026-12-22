<h1 align="center">SoilSense</h1>
<p align="center"><b>What will solar really make, save and earn on this roof?</b><br>
An honest answer for Odisha homes, worked out from electricity bills and the weather.</p>
<p align="center">Team CodersnextDoor · 215N-GHF0 · Odisha Energy Innovation Hackathon 2027 · Problem 5, Rooftop Solar Adoption</p>

![The home calculator](ps5_soilsense/docs/img/home.png)

## The problem, in four lines

- Families are told that every kilowatt of solar makes **4 units a day**. In Bhubaneswar in July that is **51% too high**.
- Odisha credits solar only up to **90% of a year's use**. Units beyond that earn nothing, so a system that is too big wastes money.
- A net-metering bill shows units imported and exported. It **never shows what the panels made**, so nobody can check the promise.
- SoilSense works out that missing number, with a range, and turns it into one piece of advice: which size to buy.

## Open SoilSense

Pick whichever suits you. All three open the same app.

### On the web

**https://soilsense-odisha.streamlit.app** · any phone or computer, nothing to install.

It is on a free plan that sleeps when nobody has used it for a while. If it says so, press the wake-up button and wait about a minute. To keep it as an app: in Chrome or Edge choose **menu → Install** (or **Apps → Install this site as an app**); on a phone choose **Add to Home screen**.

### As a Windows app

1. On this page choose **Code → Download ZIP**, then right-click the ZIP → **Extract All**.
2. Open the folder and double-click **`INSTALL_SOILSENSE.bat`**.
3. SoilSense appears on the Desktop and in the Start menu with its own icon, and opens in its own window.

### On your own computer, without the website

| Step | Windows | macOS or Linux |
|---|---|---|
| 1 | Download and extract the ZIP as above | Download and unzip, or `git clone` |
| 2 | Double-click **`START_APP.bat`** | In a terminal in the folder: `sh start_app.sh` |
| 3 | The first start sets everything up, usually in a few minutes. Later starts take seconds | same |
| 4 | SoilSense opens in its own window | It opens in the browser |
| 5 | To stop, close the black window | Press Ctrl+C |

You do not need Python or any data. If Windows shows "Windows protected your PC", choose **More info → Run anyway**. If setup stops halfway, run it again; it carries on.

> The website and a fresh copy use real weather, tariff and subsidy rules. The homes behind the solar desk and the scores are **simulated** there, because real bills must stay on the team's machines. The calculator uses real weather, tariff and subsidy only. Its optional switch, **Adjust to sample bills**, is off by default and shows how local meter readings would shift the answer; on the website those readings are simulated too.

## Use it, step by step

### 1. My home: which size should I buy?

1. Choose the **nearest town**.
2. Enter the **units you use in a month**, or switch to **Energy charge (₹)** and type that line from your bill.
3. Enter the **roof area without shade**. The advice never exceeds what fits.
4. Read the dark box: the size to buy, and why the next one up is not worth it.
5. Look at the chart. The band is where output should fall eight times out of ten. The dashed line is the usual promise.

Below that, every size is compared side by side, with cleaning advice by month and a one-page PDF to carry to a PM Surya Ghar application.

![Every size compared](ps5_soilsense/docs/img/compare.png)

### 2. Solar desk: for the DISCOM

**Fault alerts.** Pick a home on the left. Green bars are normal bills; red ones are more than 25% below what this home should make in that weather. Two in a row means a phone call.

![Fault alerts](ps5_soilsense/docs/img/alerts.png)

**Export next month.** How many units rooftop homes should send to the grid, by division or sub-division, with low and high ends.

![Export next month](ps5_soilsense/docs/img/export.png)

**How divisions perform.** Metered output against what the weather allows. Where the lines overlap, the difference may be chance.

![How divisions perform](ps5_soilsense/docs/img/divisions.png)

**Who to approach.** Which levels of use gain most, so a campaign can start there.

![Who to approach](ps5_soilsense/docs/img/approach.png)

### 3. How well it works

Scores on homes the model never saw, each simpler model it was compared with, and our six accuracy promises from Stage 1 marked *Met* or *Missed*.

![How well it works](ps5_soilsense/docs/img/results.png)

### 4. Limits and data

What the tool must not be used for, what we are unsure of, and how data is handled.

## How it works

```mermaid
flowchart LR
  B[Monthly bills<br/>import, export, dates] --> C[Audit and clean<br/>exact bill days, install date, capacity]
  W[NASA POWER<br/>hourly weather, 24 towns] --> P[Solar physics<br/>sun, heat, dust, inverter]
  P --> E[Units each kW<br/>should have made]
  C --> E
  E --> Y[Bayesian calibration<br/>level of each division]
  Y --> M[Bill inversion<br/>units really made]
  C --> M
  M --> R[Ranges<br/>8 bills in 10]
  T[OERC tariff, 90% cap<br/>PM Surya Ghar, Odisha subsidy] --> S[Savings, payback,<br/>best size]
  R --> S
  S --> A1[Home calculator]
  R --> A2[Solar desk]
```

| Step | What happens | Why |
|---|---|---|
| 1. Audit | Counts and shares are checked against eight questions about the bills | The answers switch the cleaning rules, so nobody needs to read rows |
| 2. Clean | Bills are matched to their exact days; missing capacity is worked out | A 45-day bill compared with a 30-day month would look like a fault |
| 3. Physics | Hay–Davies sky, reflection, Faiman cell heat, PVWatts, Kimber dust | A few months of bills cannot teach a model the monsoon |
| 4. Calibrate | NumPyro (NUTS) learns each division's level and the share used at home | Small divisions borrow strength from the others |
| 5. Invert | LightGBM estimates units made, kept between units exported and a cloudless sky | No estimate can break physics |
| 6. Range | Quantiles widened by conformal calibration, circle by circle | "8 in 10" is tested on unseen bills, not assumed |
| 7. Decide | Bills are reworked on the OERC slabs and subsidies | The answer a family needs is in rupees |

One line of arithmetic ties it together: **units used = imported − exported + made**. Solve one unknown and the other follows.

More detail: [architecture](ps5_soilsense/docs/ARCHITECTURE.md) · [how we tested it](ps5_soilsense/docs/VALIDATION.md) · [model card](ps5_soilsense/docs/MODEL_CARD.md)

## Why the results can be trusted

- **165 homes were locked away** before any model was trained. Each time they are scored is logged, with the reason.
- Every fold is **split by home**, so a home never helps to predict itself.
- It is also tested on **divisions it never saw** and on **the next three months**.
- Physics matches hand calculations, and is about 4% from PVGIS on the same sunlight (our limit was 5%).
- The savings engine reproduces every cell of the table in our Stage 1 report.
- A stronger model may replace the first only by a **rule fixed in advance**, on training homes alone.

## What Stage 1 promised, and where it stands

Scores below are for the **simulated** homes in this repository, so anyone can check them. Results on the challenge homes are in the technical note, marked *Met* or *Missed*.

| Promise | Status | Evidence |
|---|---|---|
| Halve the thumb rule's monthly error | Met: 8.7% against 72.3% | `demo/metrics.json` |
| At least 25% better than physics alone, and best in every month | Met: 8.7% against 18.5%, 6 months of 6 | same file |
| Mean bias within ±3% | Met: −2.1% | same file |
| 8-in-10 range holds 75–85% of bills | Met: 78.4% | same file |
| Bayesian sampler converges | Met | same file |
| Right size: 2 kW, not 3 kW, for a 250-unit home | Met: about ₹12,350 a year, pays back in about 10 months | `tests/test_stage1_promises.py` |
| Bills reproduced to ±₹1 | **Changed.** The released data has no rupee amounts, so 20 sample bills are checked against a second method | `tests/test_stage1_promises.py` |
| Fault alert when export stays under P10 for two months | **Changed.** Two bills in a row, each 25% below the home's own earlier level. On simulated homes the alert caught 5 of 12 planted faults, with no false alarms | `demo/twin_alerts.json` |
| Export forecast by area | Met by division and sub-division. The data does not name feeders | Solar desk page |
| Summary for a PM Surya Ghar application | Met. Name and consumer number are left blank on purpose | `app/summary_pdf.py` |
| Dust layer lowers dry-season error | **Not shown.** No simulated solar bill falls in the dry season | `demo/deep_checks.json` |
| Ranges narrower than weather history alone | **Not measured** as a separate comparison | |
| Usability test with people outside the team | **Not done yet.** Planned for the pilot | |
| Role-based access and an audit log | **Not built.** The app has no accounts and shows only groups and simulated homes. Needed before a DISCOM puts real homes in it | |

## Run the full pipeline

For developers. Needs about 4 GB of free disk space.

```powershell
python -m pip install uv
python -m uv venv --python 3.12 .venv
python -m uv pip install --python .venv\Scripts\python.exe -r ps5_soilsense\requirements.txt
python -m uv pip install --python .venv\Scripts\python.exe -e ps5_soilsense
.\tools\install_hooks.ps1

cd ps5_soilsense
.\run_all.ps1 -Synthetic -Fast    # quick check on simulated homes
.\run_all.ps1 -Synthetic          # the full run on simulated homes, about an hour
.\run_all.ps1                     # challenge data, team machines only
```

`run_all.ps1` fetches public weather, runs the tests, trains and scores the model, compares the second model, runs the harder tests and prints the business case. On the challenge data it goes through `scripts/safe_run.py`, which prints only OK or FAILED.

### Run only the tests

They use simulated homes, so no challenge data is needed. From `ps5_soilsense`:

```powershell
..\.venv\Scripts\python.exe -m pytest -q
..\.venv\Scripts\ruff.exe check .
..\.venv\Scripts\python.exe ..\tools\leak_guard.py --all
```

`tests/test_challenger.py` trains models and takes the longest.

### Where each number in the technical note comes from

| Number | File |
|---|---|
| Error on sealed homes, model by model, coverage, size advice | `reports/<mode>/metrics.json` → `validation` |
| 90% intervals and paired comparisons | `metrics.json` → `validation.bootstrap` |
| Second model against the first | `reports/<mode>/challenge.json` |
| New division, next three months, dust, rupee error | `reports/<mode>/deep_checks.json` |
| Physics checks, thumb-rule error by month, sensitivity | `reports/physics_checks.json` |
| Household savings table | `pytest tests/test_economics.py -v` |
| ROI, IRR, payback, downside cases | `python -m soilsense.business` |

Seed 2027, pinned versions, a fixed number of search trials: two runs give the same metrics.

### Build the deck and the note

```powershell
python scripts\safe_run.py deck      # build\CodersnextDoor_Stage2_P5.pdf, needs PowerPoint
python scripts\safe_run.py note      # build\CodersnextDoor_Stage2_Technical_Note.pdf
```

Both read their numbers through `src/soilsense/facts.py`, so they always agree with the app, and a missed target is printed as missed.

## What is where

| Folder | What is in it |
|---|---|
| `INSTALL_SOILSENSE.bat` | adds SoilSense to the Desktop and Start menu |
| `START_APP.bat`, `start_app.sh` | runs the app on your own computer |
| `ps5_soilsense/app/` | the app |
| `ps5_soilsense/src/soilsense/` | cleaning, weather, physics, models, evaluation, savings |
| `ps5_soilsense/config/` | every setting, and every tariff and subsidy figure with its source and date |
| `ps5_soilsense/demo/` | simulated results and public weather, so a fresh copy opens at once |
| `ps5_soilsense/tests/` | tests, all on simulated homes |
| `ps5_soilsense/docs/` | architecture, validation, model card, screenshots |
| `tools/` | the guard that keeps data out of the repository |

## Data rules we follow

- Challenge data lives outside the repository and is never committed. `.gitignore`, a pre-commit hook and CI all block data files, consumer numbers and keys.
- No bill leaves the team's machines. Only town coordinates go to NASA POWER and PVGIS.
- The app shows groups of at least five homes. What a household types is not stored.
- Optional: live PM2.5 for the dust what-if needs a `DATA_GOV_IN_KEY` in a `.env` file, which git ignores.

## Team

Mitun S (lead, physics) · Arjhun V K (machine learning) · Darshan Seenivasakumar (data) · Nithin S (app) · Gururajan Giridharan (research and business case)
Sri Krishna College of Engineering & Technology
