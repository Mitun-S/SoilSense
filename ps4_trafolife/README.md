# TrafoLife (Problem 4)

Ranks distribution transformers by the chance of a breakdown in the coming months, from past maintenance records and crew notes. An IEC 60076-7 heat model adds insulation wear for units that can be linked to the asset list.

```powershell
cd ps4_trafolife
$env:PYTHONPATH = "src"
..\.venv\Scripts\python.exe -m trafolife.run --twin      # simulated records, anyone can run it
..\.venv\Scripts\python.exe -m pytest -q tests

$env:TRAFOLIFE_DATA = "D:\path\outside\the\repo\statement_4"
..\.venv\Scripts\python.exe scripts\safe_run.py run      # challenge records, prints OK or FAILED only
..\.venv\Scripts\python.exe scripts\safe_run.py deck     # build\CodersnextDoor_Stage2_P4.pdf
```

Uses the environment installed for `ps5_soilsense`. Results go to `reports/<mode>/metrics.json` (counts and scores); the ranked list goes to `predictions/` and stays on the machine. The Problem 4 part of the technical note is `note_section.py`.

| File | What it does |
|---|---|
| `src/trafolife/thermal.py` | IEC 60076-7 hot spot and ageing, with its reference checks |
| `src/trafolife/core.py` | Reading, linking to the asset list, clues, features, scoring |
| `src/trafolife/run.py` | The whole run: choose on earlier windows, score April–May, rank June–September |
| `src/trafolife/twin.py` | Simulated records with the same columns |
