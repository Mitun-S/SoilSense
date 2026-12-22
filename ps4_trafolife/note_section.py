"""The Problem 4 part of the shared technical note. Called by ../ps5_soilsense/scripts/build_note.py."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

HERE = Path(__file__).parent


def _pct(x):
    return f"{int(100 * x + 0.5)}%"


def story(st: dict, mode: str) -> list:
    m = json.loads((HERE / "reports" / ("real" if mode == "real" else "twin") / "metrics.json").read_text(encoding="utf-8"))
    o, h = m["ours"], m["heat_example"]
    best = next(r for r in m["baselines"] if r["name"] == m["strongest_baseline"])

    def p(t):
        return Paragraph(t.replace("'", "’"), st["p"])

    def li(t):
        return Paragraph(t.replace("'", "’"), st["li"], bulletText="•")

    def table(rows, widths):
        t = Table([[Paragraph(str(c), st["head" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)], colWidths=[w * mm for w in widths], hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EAF4F2"), colors.white]),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
        return t

    if m["beats_all"] and m["clear"]:
        verdict = f"It beats every simple rule, in {_pct(o['better_in'])} of resamples against the strongest."
    elif m["beats_all"]:
        verdict = f"It is ahead of every simple rule, but the lead over the strongest holds in only {_pct(o['better_in'])} of resamples, so it is not proven."
    else:
        verdict = f"It does not beat the strongest simple rule, “{best['name'].lower()}”. Until more records are in, we would use that rule."
    target = "met" if o["recall"] >= 0.30 and m["beats_all"] else "missed"
    names = {"history": "Past records only", "notes": "Crew notes only", "heat": "Load and heat only"}
    model = "a regularised logistic model" if m["chosen"]["kind"] == "logistic" else "shallow boosted trees"
    return [
        Paragraph("Problem 4: TrafoLife, which transformers to check first", st["title"]), Spacer(1, 2),
        Paragraph("Code in <b>ps4_trafolife/</b>", st["sub"]),
        p(f"TrafoLife ranks transformers by the chance of a breakdown in the coming months, from past maintenance records and crew notes. Checking the top tenth of units in April–May 2026 "
          f"would have caught <b>{_pct(o['recall'])}</b> of the breakdowns. {verdict}"),
        Paragraph("1. Data", st["h"]),
        p(f"We used {m['records']['train']} records before April 2026 ({m['breakdowns']['train']} breakdowns) to learn and {m['records']['val']} from April–May ({m['breakdowns']['val']} breakdowns) to score. "
          f"{m['records_left_out']} records without a unit number or date were left out. The records use their own transformer numbers, with no link to the asset list. Matching names with a similarity limit and a clear winner "
          f"linked {_pct(m['linked_share'])} of units. " + ("Load and heat are therefore used for the linked units." if m["heat_used"] else "That is too few, so load and heat are <b>not</b> used in the ranking.")),
        Paragraph("2. Method", st["h"]),
        p("<b>Records and notes.</b> For each unit: counts and recency of breakdowns, corrective and preventive jobs, hours out of service, counts of eight groups of crew words (oil, heat, fuse, bushing, earthing, "
          "overload, weather, winding), and a compact summary of its notes. Everything is dated before the window being ranked; a test proves that changing later records changes nothing."),
        p(f"<b>Model.</b> With so few breakdowns a large model would memorise them. We compared five strengths of a logistic model and one tree model on earlier two-month windows, and kept {model}."),
        p(f"<b>Heat.</b> The IEC 60076-7 difference equations run on NASA POWER air temperature with 20 evening-peak day shapes. They reproduce the standard's rated point ({m['iec']['rated_hot_spot']:.1f} °C, wear 1) and the "
          f"closed form at 1.2 times load ({m['iec']['ode_1p2']:.3f} °C both ways). In April–May 2026 insulation wears at {h['1.0']:.1f}, {h['1.2']:.1f} and {h['1.4']:.1f} times the normal rate for evening peaks of 1.0, 1.2 and 1.4 times rating."),
        Paragraph("3. Results on April–May 2026", st["h"]),
        p(f"{m['val_units']} units had a record in the window and {m['val_units_broken']} of them broke down. The list holds {m['top_units']} units."),
        table([["Rule", "Breakdowns caught", "90% interval", "Average precision"]] + [[r["name"], _pct(r["recall"]), f"{_pct(r['ci90'][0])} to {_pct(r['ci90'][1])}", f"{r['ap']:.2f}"] for r in [*m["baselines"], o]], [62, 36, 36, 34]),
        Spacer(1, 4),
        p(f"<b>Stage 1 target</b> (at least 30%, above every baseline): {target}. One unit moves the score by {_pct(1 / max(1, m['val_units_broken']))}, so the interval matters more than the number. "
          "By source: " + ", ".join(f"{names[r['name']].lower()} {_pct(r['recall'])}" for r in m["ablation"]) + "."),
        p(f"The {m['candidates']} candidates for June–September are ranked with April–May added to the training records. The list stays on team machines."),
        Paragraph("4. What changed since Stage 1, and limits", st["h"]),
        li(f"{_pct(1 - m['val_units_seen_before'])} of the units scored had no earlier record. The model can only give them the average risk."),
        li("The candidate list appears to hold units that get some record in the window, so April–May was built the same way. In use, a DISCOM would rank every unit."),
        li("The crew-word list has not been checked against hand-labelled notes, and a compact character model replaced the language model named in Stage 1."),
        li("May loads were measured inside the scoring window, and one site's weather stands in for masked places."),
        li("There is no app for this problem yet. The output is a ranked file with the main reason for each unit."),
        li("Stage 1 gave a payback of 20 months. The cash flow shown there gives 19."),
        Paragraph("5. Reproduce", st["h"]),
        Paragraph("cd ps4_trafolife<br/>$env:PYTHONPATH = 'src'; python -m trafolife.run --twin &nbsp;&nbsp;&nbsp; simulated records, anyone can run it<br/>"
                  "python -m trafolife.run &nbsp;&nbsp;&nbsp; challenge records from TRAFOLIFE_DATA; writes reports/real/metrics.json", st["code"]),
    ]
