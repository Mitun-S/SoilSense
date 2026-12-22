"""Build the technical note (PDF, at most 4 pages) from the same metrics files as the deck.

    python scripts/build_note.py                 # results on the challenge data (team machines)
    python scripts/build_note.py --synthetic     # same layout on the synthetic twin, marked on every page

Prints only the page count.
"""
from __future__ import annotations

import argparse
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from soilsense import facts
from soilsense.config import PKG_ROOT, RunPaths
from soilsense.facts import inr, pct
from soilsense.pdf_fonts import fonts

TEAL, INK, SLATE, TINT = (colors.HexColor(c) for c in ("#0F766E", "#12312F", "#475569", "#EAF4F2"))
RED = colors.HexColor("#B91C1C")
WIDTH = A4[0] - 32 * mm - 12          # page less margins and the frame's own padding


def styles() -> dict:
    reg, bold = fonts()
    base = dict(fontName=reg, fontSize=9.6, leading=11.9, textColor=INK, alignment=TA_LEFT)
    return {
        "p": ParagraphStyle("p", **base, spaceAfter=4),
        "li": ParagraphStyle("li", **base, leftIndent=10, bulletIndent=1, spaceAfter=1.5),
        "h": ParagraphStyle("h", **{**base, "fontName": bold, "fontSize": 11.5, "leading": 14, "textColor": TEAL}, spaceBefore=6, spaceAfter=2),
        "title": ParagraphStyle("title", **{**base, "fontName": bold, "fontSize": 17, "leading": 20}),
        "sub": ParagraphStyle("sub", **{**base, "fontSize": 9.2, "textColor": SLATE}, spaceAfter=5),
        "cap": ParagraphStyle("cap", **{**base, "fontSize": 8.3, "leading": 10, "textColor": SLATE}, spaceAfter=4),
        "cell": ParagraphStyle("cell", **{**base, "fontSize": 8.6, "leading": 10.2}),
        "head": ParagraphStyle("head", **{**base, "fontName": bold, "fontSize": 8.6, "leading": 10.2, "textColor": colors.white}),
        "code": ParagraphStyle("code", **{**base, "fontSize": 8.8, "leading": 11.2}, backColor=TINT, borderPadding=4, spaceBefore=4, spaceAfter=7),
    }


def table(st: dict, rows: list[list[str]], widths: list[float]) -> Table:
    data = [[Paragraph(str(c), st["head" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), TEAL), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [TINT, colors.white]),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t


def ps5(st: dict, f: dict) -> list:
    v, a, cv, h = f["v"], f["audit"], f["cv"], f["home"]
    p, li = (lambda t: Paragraph(t.replace("'", "’"), st["p"])), (lambda t: Paragraph(t.replace("'", "’"), st["li"], bulletText="•"))
    hd = lambda t: Paragraph(t, st["h"])   # noqa: E731
    s2, s3 = h["sizes"][2], h["sizes"][3]
    ratio = a["H7_billing"].get("long_gap_import_over_normal_import") or 0
    out = [
        Paragraph("SoilSense: rooftop solar output recovered from the electricity bill", st["title"]), Spacer(1, 2),
        Paragraph("Problem 5 · Team CodersnextDoor · 215N-GHF0 · Mitun S, Arjhun V K, Darshan Seenivasakumar, Nithin S, Gururajan Giridharan · "
                  "code in <b>ps5_soilsense/</b>", st["sub"]),
        p("A net-metering bill shows units imported (I) and exported (E). It does not show what the panels generated (G). SoilSense estimates G for each "
          "bill, with a range. Consumption follows from C = I − E + G, and the size, savings and payback advice follow from both. "
          f"On {f['homes']['val']} homes kept out of all training, monthly error (WAPE) is <b>{pct(f['wape']['M3_full'])}</b>, against "
          f"{pct(f['wape']['M0_thumb'])} for the usual rule of 4 units per kW per day."),
        hd("1. Data and what the audit changed"),
        p(f"We used the released split: {f['homes']['train']} / {f['homes']['val']} / {f['homes']['test']} homes and {f['bills']['train']:,} / {f['bills']['val']:,} / "
          f"{f['bills']['test']:,} bills for train, validation and test. An automatic audit runs first and its findings set the cleaning rules:"),
        li(f"{pct(a['H4_capacity']['pack_zero_share'], 0)} of training homes record a capacity of 0. We use the sanctioned load, or infer capacity from the best month's export against physics."),
        li(f"{pct(a['H7_billing'].get('long_gap_bill_share'))} of bills follow a skipped month. "
           + (f"They carry {ratio:.1f} times a normal month's import, so the bill period is the full gap." if ratio > 1.4 else "Their bill period is capped at 45 days.")),
        li(f"{pct(a['H1_install']['zero_generation_after_install_share'])} of bills after installation have no generation reading. They are left out of training."),
        li(f"Export is within generation on {pct(a['H2_export_vs_generation']['export_le_generation_share'])} of bills, so it is a safe lower limit."),
        hd("2. Method"),
        p("<b>In symbols.</b> For a bill covering days D of a home with k kilowatts: expected output Y = Σ<sub>D</sub> P<sub>ac</sub>(sun, heat, wind, dust) per kW; "
          "generation G = m · Y · k, where m is the home's level; export E = G − S, where S is solar used at home; use C = I − E + G. Only I and E are on the bill. "
          "Bills before installation give the home's usual use B, so S is close to B − I. Physics gives Y. The model solves for G inside E ≤ G ≤ 1.1 · Y<sub>clear sky</sub> · k."),
        p("<b>Physics.</b> NASA POWER hourly weather for 24 towns goes through a pvlib chain: Hay–Davies sky, angle-of-incidence losses on beam and diffuse light, "
          "Faiman cell temperature, PVWatts DC and inverter models, 12.3% system losses, and Kimber dust with rain cleaning. The result is summed over the exact days of each bill, "
          "counting only days after installation."),
        p("<b>Calibration.</b> A Bayesian model (NumPyro, NUTS, 4 chains) learns each division's output relative to physics and the share of solar a home uses itself. "
          "It must pass R-hat &lt; 1.01, ESS &gt; 400, no divergences and E-BFMI &gt; 0.3, or its outputs are dropped from the model."),
        p(f"<b>Bill inversion.</b> LightGBM estimates G from the bill, the home's own use before solar, the physics and the calibration. The loss was chosen on cross-validation "
          f"({cv['objective'].replace('_', ' ')}), with {cv['optuna']['trials']} Optuna trials and 5 folds grouped by home. Every estimate is held inside E ≤ G ≤ 1.1 × clear-sky output × kW; "
          f"this moved {pct(f['clipped'])} of validation bills."),
        p("<b>Ranges.</b> P10 and P90 come from quantile models, widened by conformal calibration for each circle (Romano et al., 2019)."),
        p(f"<b>Money.</b> Bills are recomputed on the OERC FY2026-27 slabs with yearly settlement, the 90% credit cap and both subsidies. For a 250-unit home in Bhubaneswar "
          f"(clean panels, 2010–2024 weather), 2 kW saves {inr(s2['savings_inr']['p50'])} a year for {inr(s2['net_cost'])} net; 3 kW saves {inr(s3['savings_inr']['p50'])} for {inr(s3['net_cost'])}. We advise the size that leaves the family with the most after ten years."),
        hd("3. Results on the sealed homes"),
        p(facts.seal_sentence(f) + " " + f"Before that we rehearsed on held-back training homes. Scores cover {v['post_install_rows']:,} bills after installation."),
    ]
    ladder = [["Model", "WAPE", "90% interval"]] + [
        [facts.MODEL_LABELS[k], pct(f["wape"][k]), "{} to {}".format(*(pct(x) for x in v["bootstrap"]["wape_ci90"][k]))] for k in facts.MODEL_LABELS if k in f["wape"]]
    prom = [["Stage 1 promise", "Target", "Result", ""]] + [
        [q["promise"], q["target"].replace("<", "&lt;").replace(">", "&gt;"), q["result"],
         f'<font color="{"#0F766E" if q["met"] else "#B91C1C"}"><b>{"Met" if q["met"] else "Missed"}</b></font>'] for q in f["promises"]]
    pair = Table([[table(st, ladder, [38, 14, 26]), table(st, prom, [41, 23, 16, 13.5])]], colWidths=[80 * mm, 93.7 * mm], hAlign="LEFT")
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    hl, z, al, tw = v["home_level"], v["sizing_agreement"], v["alerts"], f["twin_alerts"]
    out += [pair, Paragraph("Intervals: 1,000 resamples of whole homes. “+” rows add one group of inputs at a time.", st["cap"])]
    fig = RunPaths(f["mode"]).figs / "monthly_error.png"
    text = [
        p(f"<b>For a household.</b> The total since installation is within 10% of the meter for {pct(hl['within_10pct_M3'], 0)} of homes (thumb rule: {pct(hl['within_10pct_M0'], 0)}). "
          f"Sized by the 90% rule, our estimate and the true meter agree for {pct(z['exact_agreement'], 0)} of homes, and is within 1 kW for {pct(z['within_1kw'], 0)}."),
        p("<b>Which layers earn their place.</b> " + facts.baseline_sentence(f).replace("adding it", "adding the use before solar") + " " + facts.bayes_sentence(f)),
        p(f"<b>Fault alerts.</b> A home goes on watch when one bill, corrected for weather, falls 25% below its own earlier level, and on alert after two in a row. In the sealed homes "
          f"{al['homes_on_watch']} are on watch and {al['homes_flagged']} on alert; the data cannot say which are real faults. On {tw['homes']} simulated homes with {tw['faulty_homes']} planted faults, "
          f"watch caught {tw['watch']['true_positive']} with {tw['watch']['false_positive']} false alarms and alert caught {tw['alert']['true_positive']} with {tw['alert']['false_positive']}."),
    ]
    out += text[:2]
    text = text[2:]
    short = facts.misses(f)
    if short:
        out += [p("<b>What fell short, and what we do about it.</b>"), *[li(f"{m['gap']} {m['meaning']} {m['action']}") for m in short]]
    names = {"recorded": "Capacity recorded", "recorded_ambiguous": "Capacity recorded, doubtful", "sanctioned_load": "Capacity from sanctioned load", "watts": "Capacity in watts",
             "inferred": "Capacity worked out"}
    seg = [("System size", r["segment"], r) for r in v["segments"]["capacity_band"]] + [("Capacity source", names.get(r["segment"], r["segment"]), r) for r in v["segments"]["kwp_source"]]
    seg += [("Bill", r["segment"].capitalize(), r) for r in v["segments"]["since_install"]]
    out += [p("<b>Where the error sits.</b> Groups with at least 20 bills on the sealed homes:"),
            table(st, [["Group", "", "Bills", "SoilSense", "Physics", "Thumb rule", "In range"]] + [[g, n, f"{r['rows']:,}", pct(r["M3_full"]), pct(r["M1_physics"]), pct(r["M0_thumb"]), pct(r["picp"], 0)]
                                                                                            for g, n, r in seg], [28, 48, 16, 21, 19, 22, 19.7]), Spacer(1, 5)]
    hard = facts.hard_tests(f)
    if f["challenge"]:
        out.append(p("<b>A second model.</b> " + facts.challenge_sentence(f) + f" The comparison refitted everything inside 5 folds of training homes, with {f['challenge']['trials']} "
                     "trials in each. The rule was fixed and committed before the run: better in at least 95% of resamples, coverage 75–85%, bias within ±3%."))
    if hard:
        r, n = f["deep"]["rupees"], f["deep"]["new_division"]
        out += [p("<b>Harder tests, on training homes.</b>"),
                table(st, [["Error on", "How", "Bills", "SoilSense", "Physics", "Thumb rule"]] + [[h["test"], h["detail"], f"{h['bills']:,}", pct(h["model"]), pct(h["physics"]), pct(h["thumb"])]
                                                                                             for h in hard], [48, 55, 15, 19, 17, 19.7]), Spacer(1, 4),
                p(f"SoilSense beats physics alone in {n['beats_physics_in']} of {n['divisions']} unseen divisions and the thumb rule in {n['beats_thumb_in']}. <b>In rupees,</b> the saving we work out "
                  f"for a month is typically within ₹{r['model']['median_abs']:.0f} of the metered one (physics ₹{r['physics']['median_abs']:.0f}, thumb rule ₹{r['thumb']['median_abs']:.0f}). "
                  f"<b>Dust.</b> {facts.dust_sentence(f)}")]
    if fig.exists():
        w = 84 * mm
        img = Image(str(fig))
        img.drawWidth, img.drawHeight = w, w * img.imageHeight / img.imageWidth
        side = Table([[text, img]], colWidths=[WIDTH - w - 4 * mm, w + 4 * mm], hAlign="LEFT")
        side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (0, 0), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0)]))
        out.append(side)
    else:
        out += text
    out += [
        hd("4. How the physics and the money were checked"),
        li("<b>Equations.</b> DC, inverter, cell temperature and reflection formulas match hand calculations; the dust model matches its closed form."),
        li(f"<b>Outside reference.</b> On identical sunlight our chain is within {pct(max(f['l2']))} of PVGIS in three towns. NASA POWER gives 10–13% less sunlight there than PVGIS does, so the level is learned from bills."),
        li("<b>Money.</b> Tests reproduce all nine cells of the Stage 1 savings table, the ₹0 surplus rule and the business case (return 85%, payback 18 months)."),
        *([li("<b>Other choices.</b> Change in yearly output if we had chosen differently: " + ", ".join(
            f"{k if k.startswith('Perez') else k[0].lower() + k[1:]} {100 * x:+.1f}%".replace("-", "−") for k, x in f["sensitivity"]["change"].items()) + ".")] if f["sensitivity"].get("change") else []),
        li("<b>Repeatability.</b> Two complete runs on the synthetic data gave identical metrics."),
        hd("5. What changed since Stage 1, and known limits"),
        li("Stage 1 promised to match 20 real bills to ±₹1. The released data has no rupee amounts, so we test the slab arithmetic by hand instead."),
        li("The Stage 1 report set the error target on export. Export is given for every home, so we score generation, the unknown quantity."),
        *([] if hard else [li("We have not yet tested the dust layer separately, held out whole divisions, or held out the last months.")]),
        li("Export is forecast by sub-division, because the released data does not name feeders."),
        li("Weather is per town. Roof tilt, direction and shade are unknown, so a newly shaded roof looks like a fault."),
        li("A home with a fault from its first day is not caught, because it has no better level to compare with."),
        hd("6. The app, and how a DISCOM would use it"),
        p("The app is online at <b>soilsense-odisha.streamlit.app</b> and also installs on a Windows computer. <b>For a family.</b> The home page asks for the town, monthly units (or the energy charge in rupees) and roof area. It answers with a size, the yearly saving and payback as ranges, a comparison of every size, "
          "cleaning advice for the month, and a one-page summary for a PM Surya Ghar application. <b>For the solar desk:</b> fault alerts, next month's export by division and sub-division, metered output against "
          "what the weather allowed, and the levels of use that gain most from solar."),
        p("<b>Pilot.</b> One TPCODL circle for eight weeks, using the monthly billing export it already produces: no new meters and no change to the billing system. One circle uses the tool and a similar one does not; we compare "
          "applications finished, size chosen and disputes. The build costs ₹9 lakh and running it about ₹5,000 a month. At ₹12 lakh a year from each DISCOM it pays back in 18 months if all four join, 28 if three join a year late, "
          "and not within three years if only two ever join."),
        p("<b>Safety.</b> An alert starts a phone call; it never changes a bill or cuts supply. The app shows groups of at least five homes and stores nothing a visitor types. The public version runs on simulated homes with real weather, "
          "tariff and subsidy rules."),
        KeepTogether([hd("7. Reproduce"),
                      Paragraph("START_APP.bat &nbsp;&nbsp;&nbsp; opens the app on any computer<br/>cd ps5_soilsense<br/>.\\run_all.ps1 -Synthetic &nbsp;&nbsp;&nbsp; anyone can run this, no challenge data needed<br/>"
                                ".\\run_all.ps1 &nbsp;&nbsp;&nbsp; challenge data, team machines only; writes reports/real/metrics.json, the source of every number above", st["code"]),
                      p("Seed 2027, pinned versions, about an hour on a laptop. Bill data stays on team machines; only town coordinates go to NASA POWER and PVGIS.")]),
    ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    mode = "synthetic" if a.synthetic else "real"
    f, st = facts.load(mode), styles()
    out = PKG_ROOT / "build"
    out.mkdir(exist_ok=True)
    pdf = out / ("SYNTHETIC_layout_test_note.pdf" if a.synthetic else "CodersnextDoor_Stage2_Technical_Note.pdf")
    used: dict = {}

    def page(c, doc):
        c.setFont("Body", 8)
        c.setFillColor(SLATE)
        c.drawRightString(A4[0] - 16 * mm, 8 * mm, f"CodersnextDoor · 215N-GHF0 · technical note · page {doc.page}")
        if a.synthetic:
            c.setFillColor(RED)
            c.drawString(16 * mm, 8 * mm, "LAYOUT TEST ON SYNTHETIC DATA. NOT RESULTS.")
        used["pages"] = doc.page

    doc = SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=13 * mm, bottomMargin=14 * mm,
                            title="Technical note - CodersnextDoor", author="CodersnextDoor")
    doc.build(ps5(st, f), onFirstPage=page, onLaterPages=page)
    print(f"note: {used['pages']} pages (limit 4)")
    return 0 if used["pages"] <= 4 else 1


if __name__ == "__main__":
    sys.exit(main())
