"""Build the PS4 deck from reports/<mode>/metrics.json. Uses the slide tools in ../ps5_soilsense/scripts.

    python scripts/build_deck.py [--twin] [--png]
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from pptx.enum.chart import XL_CHART_TYPE

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "ps5_soilsense" / "src")]
spec = importlib.util.spec_from_file_location("deck_tools", ROOT.parent / "ps5_soilsense" / "scripts" / "build_deck.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)

def pct(x: float) -> str:
    return f"{int(100 * x + 0.5)}%"


CHECKS = [("Oil words in notes", "Oil level, leaks, breather"), ("Heat or burning words", "Terminals, phase currents at evening peak"),
          ("Repeated fuse operations", "Fuse size, faults on the low-voltage side"), ("Earthing words", "Earth resistance"), ("Recent repair or breakdown", "Repeat the last job's check")]


def verdict(m: dict) -> str:
    o, b = m["ours"], next(r for r in m["baselines"] if r["name"] == m["strongest_baseline"])
    if m["clear"] and m["beats_all"]:
        return f"It beats every simple rule, and the lead holds in {pct(o['better_in'])} of resamples."
    if m["beats_all"]:
        return f"It is ahead of every simple rule, but with {m['val_units_broken']} breakdowns to score on, the lead is not certain ({pct(o['better_in'])} of resamples)."
    return f"It does not beat the best simple rule, “{b['name'].lower()}”, which catches {pct(b['recall'])}. We would use that rule until more records are in."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    m = json.loads((ROOT / "reports" / ("twin" if a.twin else "real") / "metrics.json").read_text(encoding="utf-8"))
    m["synthetic"] = a.twin
    d = K.Deck(m, "TrafoLife", "TrafoLife - Problem 4, Stage 2")
    L, o = K.LEFT, m["ours"]
    heat = m["heat_example"]

    d.slide("TrafoLife", dark=True, title_box=(0.6, 1.35, 6.4, 1.0), size=60)
    d.disc(0.6, 0.6, 0.46)
    d.text("Problem 4: Predictive Maintenance of Distribution Transformers", 1.25, 0.65, 9, 0.4, 16, K.PALE, True)
    d.text("Which transformers should a crew check first this summer? A ranked list from the DISCOM's own repair records and crew notes, with a heat model that follows the IEC standard.",
           0.6, 2.5, 5.9, 1.6, 20, K.WHITE)
    d.text([[(n, {"bold": True, "color": K.WHITE}), (f"  {r}", {"color": K.PALE})] for n, r in K.TEAM], 0.6, 4.35, 5.9, 1.75, 15, gap=3)
    d.text("Team CodersnextDoor · Sri Krishna College of Engineering & Technology", 0.6, 6.25, 6.2, 0.32, 14, K.PALE)
    d.text("How fast insulation wears, April and May 2026", 7.2, 1.45, 5.5, 0.35, 16, K.WHITE, True)
    d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 7.0, 1.9, 5.85, 3.9, ["Peak at rating", "20% over", "40% over"], [("Wear", list(heat.values()))], [K.AMBER], fmt="0.0\"×\"", gap=70, size=14)
    d.text("1× is normal life. Bhubaneswar air temperature, IEC 60076-7.", 7.2, 5.9, 5.5, 0.35, 14, K.PALE)

    d.slide("Odisha loses about 26 transformers a day", "Problem understanding")
    d.stat(L, 1.95, 3.7, "9,477", "of 3.19 lakh transformers failed in FY 2025-26, or 2.97% (OERC reviews).")
    d.stat(L + 4.1, 1.95, 3.7, "24–48 h", "is the time OERC allows for a replacement. A neighbourhood can be dark until then.")
    d.stat(L + 8.2, 1.95, 3.7, "₹70,000", "is the average repair, from TPCODL's own figures.")
    for i, (h, b) in enumerate((("What crews do today", "Rounds by calendar, then repair after a breakdown is reported."), ("What they already know", "Crews write down oil leaks, blown fuses and hot terminals. Nobody counts those notes."),
                                ("What gets in the way", "Repair records use their own transformer numbers, with no link to the asset list or the load file."))):
        d.block(L + i * 4.11, 4.05, 3.91, 2.2, h, b)

    d.slide("A little overload in summer burns years of life", "Problem understanding")
    v = list(heat.values())
    d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.9, 6.6, 4.5, ["At rating", "20% over", "40% over"], [("Wear", v)], [K.TEAL], fmt="0.0\"×\"", gap=70, title="Insulation wear by evening peak load, April–May 2026", size=14)
    d.text("Our run of the IEC 60076-7 model on NASA POWER hourly air temperature for Bhubaneswar, 20 evening-peak day shapes.", L, 6.45, 6.4, 0.5, 12, K.SLATE)
    d.stat(7.6, 1.95, 5, "+6 °C", "at the hottest point doubles the wear. So load and heat together matter far more than either alone.")
    d.block(7.6, 3.9, 5.13, 2.6, "The model is checked, not trusted", [f"Rated load: {m['iec']['rated_hot_spot']:.1f} °C, wear exactly 1.", f"20% over at 30 °C: {m['iec']['ode_1p2']:.3f} °C step by step, {m['iec']['closed_form_1p2']:.3f} °C by formula.", "6 °C hotter: wear doubles."])

    d.slide("A crew gets a short list, with a first check for each unit", "What the user sees")
    d.table([["Why it is on the list", "Check first"], *[list(c) for c in CHECKS]], L, 2.0, [3.4, 4.0], row_h=0.62, size=15)
    d.text("The reason comes from the record that pushed the unit up the list. The map from reason to check is ours and needs a DISCOM engineer's review.", L, 5.95, 7.4, 0.6, 13, K.SLATE)
    d.card(8.4, 2.0, 4.33, 4.6, K.DEEP)
    d.text("Each round", 8.7, 2.2, 3.7, 0.35, 16, K.PALE, True)
    d.text(f"{m['top_units']} of {m['val_units']}", 8.7, 2.6, 3.8, 0.7, 36, K.WHITE, True, K.HEAD)
    d.text("units to check: the top tenth, about what crews can manage", 8.7, 3.35, 3.7, 0.75, 15, K.PALE)
    d.text(f"{m['candidates']}", 8.7, 4.4, 3.8, 0.7, 36, K.AMBER, True, K.HEAD)
    d.text("candidates already ranked for June to September. The list stays on team machines.", 8.7, 5.15, 3.7, 1.0, 15, K.PALE)

    d.slide("Past records rank the units; notes add what crews saw", "Technical approach")
    steps = [("Read", "Repair records with dates, type and notes."), ("Link", "Match names to the asset list. Log every match."), ("Clues", "Count crew words: oil, fuse, heat, earthing."),
             ("Heat", "IEC wear for linked units, if enough can be linked."), ("Rank", "A small model, because breakdowns are few."), ("Check", "Reason and first check for each unit.")]
    for i, (h, b) in enumerate(steps):
        x = L + i * 2.062
        d.card(x, 1.95, 1.82, 2.45, K.DEEP if h == "Rank" else K.TINT)
        d.disc(x + 0.18, 2.12, 0.42, label=str(i + 1), size=15)
        d.text(h, x + 0.7, 2.17, 1.1, 0.35, 17, K.WHITE if h == "Rank" else K.INK, True)
        d.text(b, x + 0.18, 2.7, 1.52, 1.65, 14, K.PALE if h == "Rank" else K.SLATE)
        if i < 5:
            d.arrow(x + 1.84, 3.0, 0.2, 0.24)
    ch = "a regularised logistic model" if m["chosen"]["kind"] == "logistic" else "shallow boosted trees"
    d.block(L, 4.75, 5.95, 1.85, "Why a small model", f"The training records hold {m['breakdowns']['train']} breakdowns. A large model would memorise them. We compared six settings on earlier windows and kept {ch}.")
    d.block(L + 6.18, 4.75, 5.95, 1.85, "Does heat get used?", (f"Yes. {pct(m['linked_share'])} of units could be linked to the asset list." if m["heat_used"] else
            f"Not in the ranking. Only {pct(m['linked_share'])} of units could be linked to the asset list, too few to rely on. A shared transformer number would fix it."))

    d.slide("Nothing dated after the cut-off reaches the model", "Data and validation design")
    d.table([["Used for", "Period", "Records", "Breakdowns"], ["Learning", "before April 2026", f"{m['records']['train']:,}", m["breakdowns"]["train"]], ["Scoring", "April–May 2026", f"{m['records']['val']:,}", m["breakdowns"]["val"]],
             ["Final ranking", "June–September 2026", f"{m['candidates']} units", "hidden"]], L, 2.0, [1.7, 2.3, 1.5, 1.6], row_h=0.6, size=15)
    d.text("How we kept it honest", 8.2, 1.95, 4.5, 0.4, 19, K.INK, True)
    d.text(["Records are cut at the first day of each window.", "Settings were chosen on windows before April only.", "April–May was scored after the choice was made.", "Text features were learned on training notes only."], 8.2, 2.45, 4.5, 2.2, 15, K.SLATE, gap=7)
    d.block(L, 4.75, 5.95, 1.95, "What the data does not give", f"{pct(1 - m['val_units_seen_before'])} of the units scored in April–May had no earlier record at all. For them the model can only fall back on the average.")
    d.block(L + 6.18, 4.75, 5.95, 1.95, "What we had to assume", "The candidate list looks like units that get some record in the window, so we built the April–May test the same way. May loads were measured inside that window.")

    d.slide(f"Checking 1 unit in 10 would catch {pct(o['recall'])} of breakdowns", "Technical performance")
    rows = [*m["baselines"], o]
    d.chart(XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.85, 6.7, 4.4, [r["name"] for r in rows], [("Caught", [r["recall"] for r in rows])], [K.GREY], fmt="0%", gap=45, size=14,
            point_colors=[K.GREY] * len(m["baselines"]) + [K.TEAL], title=f"Breakdowns caught in the top {m['top_units']} of {m['val_units']} units, April–May 2026")
    d.text(f"90% interval for TrafoLife: {pct(o['ci90'][0])} to {pct(o['ci90'][1])}, from 1,000 resamples of units.", L, 6.35, 6.5, 0.35, 12, K.SLATE)
    d.block(7.5, 1.95, 5.23, 1.75, "Against simple rules", verdict(m))
    met = o["recall"] >= 0.30 and m["beats_all"]
    d.block(7.5, 3.9, 5.23, 1.3, "Our Stage 1 target", f"At least 30%, and above every baseline: {'met' if met else 'missed'}.")
    d.block(7.5, 5.4, 5.23, 1.3, "Read this with care", f"Only {m['val_units_broken']} of the {m['val_units']} units broke down, so one unit moves the score by {pct(1 / max(1, m['val_units_broken']))}.")

    d.slide("Which records carry the signal, and how far down to check", "Technical performance and innovation")
    c = m["curve"]
    d.chart(XL_CHART_TYPE.LINE_MARKERS, 0.45, 1.85, 6.6, 4.4, [pct(r["share"]) for r in c], [("TrafoLife", [r["ours"] for r in c]), (m["strongest_baseline"], [r["best_simple"] for r in c])], [K.TEAL, K.AMBER],
            legend=True, labels=False, value_axis=True, axis_max=1, title="Breakdowns caught, by share of units checked", size=13)
    nm = {"history": "Past records only", "notes": "Crew notes only", "heat": "Load and heat only"}
    d.table([["Using", f"Caught in top {pct(m['top_share'])}", "Ranking score"], *[[nm[r["name"]], pct(r["recall"]), f"{r['ap']:.2f}"] for r in m["ablation"]], ["Everything", pct(o["recall"]), f"{o['ap']:.2f}"]], 7.5, 1.95, [2.3, 1.7, 1.23], row_h=0.55, size=14)
    d.text("Ranking score is average precision: 1 is perfect, and a random order scores about the share of units that break down.", 7.5, 4.9 if m["heat_used"] else 4.4, 5.2, 0.6, 12, K.SLATE)
    d.block(7.5, 5.5, 5.23, 1.25, "What is new", "Crew notes become counted clues, and heat enters through a standard, not a guess.", size=14)

    d.slide("The DISCOM breaks even at one breakdown in ten avoided", "Impact and economic viability")
    d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.85, 6.4, 3.0, ["Build (8 weeks)", "Year 1", "Year 2", "Year 3"], [("Cost", [10, 20, 20, 20]), ("Repairs saved", [0, 21, 42, 42])], [K.GREY, K.TEAL], fmt="0", legend=True, title="₹ lakh, per 10,000 transformers", size=13)
    d.table([["Over three years", ""], ["Return", "50%"], ["IRR", "89%"], ["Payback", "19 months"]], L, 5.0, [3.2, 2.0], row_h=0.42, size=14)
    d.stat(7.4, 1.95, 2.6, "₹13 crore", "a year in repairs, if one failure in five is avoided across Odisha.", size=32)
    d.stat(10.2, 1.95, 2.6, "440 hours", "of emergency crew work a week saved statewide.", size=32)
    d.block(7.4, 3.95, 5.33, 2.75, "What this assumes", ["297 failures a year per 10,000 units, ₹70,000 a repair.", "One in five avoided from year 2, half that in year 1.", "12 crew hours per emergency.", "These are targets. The pilot has to show how many flagged units would really have failed."], size=14)

    d.slide("A pilot can settle it in one summer", "Adoption, security and responsible AI", dark=True)
    lim = [f"Few breakdowns: {m['breakdowns']['train'] + m['breakdowns']['val']} in the released records.", "The word list was not checked against hand-labelled notes, as Stage 1 planned.",
           "Places are masked, so one site's weather stands in for all." if m["heat_used"] else "Load and heat are checked but not used in the ranking, for lack of a link."]
    lim.append("There is no app yet. The ranked list is a file.")
    for i, (h, items) in enumerate((("Adoption", ["One circle uses the list, a matched one does not.", "Input: the notification export and asset list a DISCOM already has.", "One shared transformer number in both files is the single most useful change."]),
                                    ("Safety", ["Records and notes stay on team machines. Nothing goes to an outside service but one public coordinate.", "A planner approves every visit. The list never switches anything off.", "Rankings are not published. This deck shows totals only."]), ("Known limits", lim))):
        x = L + i * 4.11
        d.card(x, 1.95, 3.91, 3.7, "134E4B")
        d.text(h, x + 0.28, 2.13, 3.3, 0.4, 19, K.AMBER, True)
        d.text(items, x + 0.28, 2.65, 3.4, 2.9, 15, K.WHITE, gap=8)
    d.text("What we ask for", L, 5.95, 3, 0.4, 19, K.AMBER, True)
    d.text("One circle for one summer, with last year's records for the same units.", L + 2.4, 5.97, 9.6, 0.6, 17, K.WHITE)

    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    name = "SIMULATED_layout_test_deck" if a.twin else "CodersnextDoor_Stage2_P4"
    d.p.save(out / f"{name}.pptx")
    lines = K.export(out / f"{name}.pptx", out / f"{name}.pdf", out / "slides" if a.png and a.twin else None)
    bad = [x for x in lines if x.startswith(("OVERFLOW", "OFFSLIDE"))]
    print(f"deck: {d.n} slides, {os.path.getsize(out / f'{name}.pdf') / 1e6:.1f} MB, layout problems: {len(bad)}", *bad, sep="\n  ")
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
