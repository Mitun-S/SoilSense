"""Build the 14-slide PS5 deck from the metrics files and export it to PDF with PowerPoint.

    python scripts/build_deck.py                 # results on the challenge data (team machines)
    python scripts/build_deck.py --synthetic     # same layout on the synthetic twin, marked on every slide

Needs reports/<mode>/metrics.json from the pipeline. Prints only the slide count, file size and layout check.
App screenshots are used when present: screenshots/calculator.png and screenshots/discom.png.
"""
from __future__ import annotations

import argparse
import calendar
import os
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from soilsense import facts
from soilsense.config import PKG_ROOT
from soilsense.facts import MONTHS, inr, pct

DEEP, TEAL, TINT, AMBER = "0B3B3A", "0F766E", "EAF4F2", "F59E0B"
INK, SLATE, GREY, RED, WHITE, PALE = "12312F", "475569", "A3B1B8", "B91C1C", "FFFFFF", "BFDcd8".upper()
HEAD, BODY = "Cambria", "Calibri"
LEFT, WIDE = 0.6, 12.13
TEAM = [("Mitun S", "Team lead, physics modelling"), ("Arjhun V K", "ML engineer"),
        ("Darshan Seenivasakumar", "Data engineer"), ("Nithin S", "App developer"),
        ("Gururajan Giridharan", "Research and business case")]
SHOTS = PKG_ROOT / "screenshots"


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, f: dict, brand: str = "SoilSense", title: str = "SoilSense - Problem 5, Stage 2"):
        self.f, self.brand = f, brand
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5)
        self.p.core_properties.author = "CodersnextDoor"
        self.p.core_properties.title = title
        self.n = 0

    # ---------- building blocks ----------
    def slide(self, title: str, tag: str | None = None, dark: bool = False, title_box=(LEFT, 0.9, WIDE, 0.62), size=30):
        s = self.p.slides.add_slide(self.p.slide_layouts[5])
        self.n += 1
        self.s, self.dark = s, dark
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(DEEP if dark else WHITE)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = (Inches(v) for v in title_box)
        self._fill(t.text_frame, title, size, WHITE if dark else INK, True, HEAD, PP_ALIGN.LEFT, MSO_ANCHOR.TOP)
        if tag:
            self.disc(LEFT, 0.52, 0.2)
            self.text(tag, LEFT + 0.3, 0.49, 9, 0.3, 13, PALE if dark else TEAL, bold=True)
        self.text(f"{self.brand} · CodersnextDoor · 215N-GHF0 · {self.n}", 8.23, 7.04, 4.5, 0.3, 11,
                  PALE if dark else SLATE, align=PP_ALIGN.RIGHT)
        if self.f["synthetic"]:
            self.text("LAYOUT TEST ON SYNTHETIC DATA. NOT RESULTS.", 0.6, 7.04, 6.5, 0.3, 11, AMBER if dark else RED, bold=True)
        return s

    @staticmethod
    def _fill(tf, content, size, color, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, gap=0):
        """content: a string, or a list of paragraphs; a paragraph is a string or a list of (text, options) runs."""
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        paras = content if isinstance(content, list) else [content]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if i and gap:
                p.space_before = Pt(gap)
            for run in (para if isinstance(para, list) else [(para, {})]):
                txt, o = run
                r = p.add_run()
                r.text = txt.replace("'", "’")
                r.font.size, r.font.bold, r.font.name = Pt(o.get("size", size)), o.get("bold", bold), o.get("font", font)
                r.font.color.rgb = rgb(o.get("color", color))

    def text(self, content, x, y, w, h, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, gap=0):
        b = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        self._fill(b.text_frame, content, size, color, bold, font, align, anchor, gap)
        return b

    def disc(self, x, y, d, color=AMBER, label=None, size=16):
        o = self.s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        o.fill.solid()
        o.fill.fore_color.rgb = rgb(color)
        o.line.fill.background()
        o.shadow.inherit = False
        if label:
            self._fill(o.text_frame, label, size, INK, True, BODY, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
            o.text_frame.word_wrap = False
        return o

    def card(self, x, y, w, h, color=TINT):
        c = self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        c.adjustments[0] = min(0.12 / min(w, h), 0.5)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(color)
        c.line.fill.background()
        c.shadow.inherit = False
        return c

    def stat(self, x, y, w, big, small, color=TEAL, size=40, small_color=SLATE, h=0.95):
        self.text(big, x, y, w, size / 58, size, color, True, HEAD)
        self.text(small, x, y + size / 58 + 0.06, w, h, 14, small_color)

    def block(self, x, y, w, h, head, body, color=TINT, ink=INK, sub=SLATE, size=15):
        self.card(x, y, w, h, color)
        self.text(head, x + 0.25, y + 0.2, w - 0.5, 0.35, 17, ink, True)
        self.text(body, x + 0.25, y + 0.62, w - 0.5, h - 0.8, size, sub, gap=5)

    def table(self, rows, x, y, widths, row_h=0.42, size=14, status_col=None):
        g = self.s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows)))
        t = g.table
        g._element.graphic.graphicData.tbl.tblPr.set("bandRow", "0")
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for i, row in enumerate(rows):
            t.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(TEAL if i == 0 else (TINT if i % 2 else WHITE))
                color = WHITE if i == 0 else INK
                bold = i == 0 or j == 0
                if status_col == j and i:
                    color, bold = (TEAL if val == "Met" else RED), True
                self._fill(c.text_frame, str(val), size, color, bold, anchor=MSO_ANCHOR.MIDDLE)
                c.margin_left, c.margin_right, c.margin_top, c.margin_bottom = Inches(0.12), Inches(0.08), Inches(0.03), Inches(0.03)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
        return t

    def chart(self, kind, x, y, w, h, cats, series, colors, fmt="0%", labels=True, legend=False, point_colors=None,
              gap=60, axis_max=None, axis_min=None, value_axis=False, title=None, size=12):
        cd = CategoryChartData()
        cd.categories = cats
        for name, vals in series:
            cd.add_series(name, vals)
        frame = self.s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
        frame._element.nvGraphicFramePr.cNvPr.set("descr", title or "Chart: " + ", ".join(n for n, _ in series))
        ch = frame.chart
        ink = WHITE if self.dark else SLATE
        ch.font.size, ch.font.name, ch.font.color.rgb = Pt(size), BODY, rgb(ink)
        ch.has_title = bool(title)
        if title:
            ch.chart_title.include_in_layout = False
            self._fill(ch.chart_title.text_frame, title, 14, INK if not self.dark else WHITE, True)
        ch.has_legend = legend
        if legend:
            ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
        va, ca = ch.value_axis, ch.category_axis
        va.visible, va.has_major_gridlines = value_axis, value_axis
        va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
        if value_axis:
            va.major_gridlines.format.line.color.rgb = rgb("DCE5E4" if not self.dark else "2A5B59")
            va.format.line.fill.background()
        if axis_max is not None:
            va.maximum_scale = axis_max
        va.minimum_scale = axis_min if axis_min is not None else (None if any(z < 0 for _, vs in series for z in vs) else 0)
        ca.format.line.color.rgb = rgb(GREY)
        ca.has_major_gridlines = False
        if kind == XL_CHART_TYPE.BAR_CLUSTERED:
            ca.reverse_order = True
        for ser, color in zip(ch.plots[0].series, colors):
            if kind in (XL_CHART_TYPE.LINE, XL_CHART_TYPE.LINE_MARKERS):
                ser.format.line.color.rgb, ser.format.line.width, ser.smooth = rgb(color), Pt(3), False
                ser.marker.format.fill.solid()
                ser.marker.format.fill.fore_color.rgb = rgb(color)
                ser.marker.format.line.color.rgb = rgb(color)
            else:
                ser.format.fill.solid()
                ser.format.fill.fore_color.rgb = rgb(color)
                ser.invert_if_negative = False
        if kind not in (XL_CHART_TYPE.LINE, XL_CHART_TYPE.LINE_MARKERS):
            ch.plots[0].gap_width = gap
            for i, c in enumerate(point_colors or []):
                pt = ch.plots[0].series[0].points[i]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = rgb(c)
                dpt = pt._ser.xpath(f"c:dPt[c:idx/@val='{i}']")[0]
                for el in dpt.findall(qn("c:invertIfNegative")):
                    dpt.remove(el)
                flag = dpt.makeelement(qn("c:invertIfNegative"), {"val": "0"})   # else negative bars print hollow
                dpt.find(qn("c:idx")).addnext(flag)
        if labels:
            pl = ch.plots[0]
            pl.has_data_labels = True
            dl = pl.data_labels
            dl.number_format, dl.number_format_is_linked, dl.show_value = fmt, False, True
            dl.font.size, dl.font.bold, dl.font.color.rgb = Pt(size), True, rgb(WHITE if self.dark else INK)
            if kind not in (XL_CHART_TYPE.LINE, XL_CHART_TYPE.LINE_MARKERS):
                dl.position = XL_LABEL_POSITION.OUTSIDE_END
        return ch

    def picture(self, path: Path, x, y, w, h, alt: str):
        pic = self.s.shapes.add_picture(str(path), Inches(x), Inches(y))
        k = min(Inches(w) / pic.width, Inches(h) / pic.height)
        pic.width, pic.height = int(pic.width * k), int(pic.height * k)
        pic.left = Inches(x) + (Inches(w) - pic.width) // 2
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        return pic

    def arrow(self, x, y, w=0.34, h=0.3, color=AMBER):
        a = self.s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb(color)
        a.line.fill.background()
        a.shadow.inherit = False


def short_divs(names: list[str]) -> list[str]:
    """'SED,SALIPUR' -> 'Salipur'; the office code is added only when two divisions share a place."""
    place = [n.split(",")[-1].strip().title()[:18] for n in names]
    return [f"{p} ({n.split(',')[0].strip()[:9]})" if place.count(p) > 1 and "," in n else p for p, n in zip(place, names)]


# ---------- the slides ----------
def s01_title(d: Deck):
    f = d.f
    d.slide("SoilSense", dark=True, title_box=(0.6, 1.35, 6.4, 1.0), size=60)
    d.disc(0.6, 0.6, 0.46)
    d.text("Problem 5: Rooftop Solar Adoption Acceleration Platform", 1.25, 0.65, 8, 0.4, 16, PALE, True)
    d.text("What will rooftop solar really make, save and earn on my roof? An honest answer for every Odisha home, "
           "recovered from its own electricity bills and the weather.", 0.6, 2.5, 5.9, 1.4, 21, WHITE)
    d.text([[(n, {"bold": True, "color": WHITE}), (f"  {r}", {"color": PALE})] for n, r in TEAM], 0.6, 4.35, 5.9, 1.75, 15, gap=3)
    d.text("Team CodersnextDoor · Sri Krishna College of Engineering & Technology", 0.6, 6.2, 6.2, 0.32, 14, PALE)
    d.text("Try the app: soilsense-odisha.streamlit.app", 0.6, 6.55, 6.2, 0.32, 15, AMBER, True)
    d.text("Units a day from each kW, Bhubaneswar", 7.2, 1.45, 5.5, 0.35, 16, WHITE, True)
    ch = d.chart(XL_CHART_TYPE.LINE_MARKERS, 7.0, 1.85, 5.85, 3.9, MONTHS,
                 [("The usual promise", [4.0] * 12), ("What the weather allows", [r["p50"] for r in f["thumb"]])],
                 [AMBER, "5EEAD4"], fmt="0.0", labels=False, legend=True, value_axis=True, axis_min=2, axis_max=5, size=13)
    ch.value_axis.major_unit = 1
    d.text(f"The flat promise overshoots by {pct(f['thumb_summary']['worst_error'], 0)} in "
           f"{calendar.month_name[f['thumb_summary']['worst_month']]}.", 7.2, 5.9, 5.5, 0.35, 16, PALE)


def s02_problem(d: Deck):
    d.slide("Families are asked to buy solar on a number nobody can check", "Problem understanding")
    cols = [("The household", "Decides on a vendor's quote and one flat output figure. It cannot see what it will export, "
             "what earns nothing, or how the monsoon changes the bill.", "Delays, or buys too big a system"),
            ("The DISCOM solar desk", "Answers bill queries one by one after installation. In July 2026 MNRE flagged "
             "complaints of wrong bills after rooftop installs.", "Disputes it could have prevented"),
            ("The feeder planner", "Knows exported units only after the bill cycle, and never sees what a home "
             "generated and used itself.", "Plans blind to rooftop output")]
    for i, (h, b, pain) in enumerate(cols):
        x = LEFT + i * 4.11
        d.card(x, 1.95, 3.91, 2.75)
        d.text(h, x + 0.25, 2.15, 3.4, 0.35, 18, INK, True)
        d.text(b, x + 0.25, 2.58, 3.45, 1.5, 15, SLATE)
        d.text(pain, x + 0.25, 4.2, 3.45, 0.35, 15, TEAL, True)
    d.text("1.35 of 2.93 lakh", LEFT, 5.05, 5.0, 0.75, 40, TEAL, True, HEAD)
    d.text("Odisha applicants under PM Surya Ghar had solar running by July 2026. More than half had not got there.",
           LEFT, 5.88, 5.3, 0.8, 15, SLATE)
    d.text("The number everyone needs is missing from the bill", 6.7, 5.1, 6.0, 0.4, 18, INK, True)
    d.text("A net-metering bill shows units imported and exported. It does not show what the panels made. Without that, "
           "nobody can say whether a system is performing, or what the next home should buy.", 6.7, 5.55, 6.0, 1.15, 15, SLATE)


def s03_odisha(d: Deck):
    f = d.f
    t = f["thumb_summary"]
    d.slide(f"At the monsoon peak, the usual promise is {pct(t['worst_error'], 0)} too high", "Problem understanding")
    d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.85, 7.9, 4.35, MONTHS, [("Error", [r["thumb_error"] for r in f["thumb"]])],
            [TEAL], fmt="+0%;-0%;0%", point_colors=[AMBER if r["thumb_error"] > 0.15 else TEAL for r in f["thumb"]], gap=45,
            title="Error of “4 units per kW per day”, Bhubaneswar", size=13).category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    d.text("Clean panels, latitude tilt, NASA POWER hourly weather 2010–2024, our physics chain. Amber: more than 15% too high.",
           LEFT, 6.3, 7.6, 0.55, 12, SLATE)
    x = 8.85
    d.stat(x, 1.9, 3.9, "90%", "of a year's use is the most that solar can be credited (OERC 2023). Units beyond it earn ₹0.", h=0.75)
    high = sum(r["thumb_error"] > 0.15 for r in f["thumb"])
    d.stat(x, 3.5, 3.9, f"{high} months", "of the year the promise is more than 15% too high. Cloud, heat and dust all move the output.", h=0.75)
    d.card(x, 5.1, 3.88, 1.6)
    d.text("The baseline we had to beat", x + 0.22, 5.26, 3.5, 0.3, 16, INK, True)
    d.text("The flat 4-unit rule, scored as monthly error (WAPE) on homes the model has never seen.", x + 0.22, 5.62, 3.45, 0.95, 14, SLATE)


def s04_user(d: Deck):
    f = d.f
    h = f["home"]
    rec, big = h["recommended_kw"], h["recommended_kw"] + 1
    r, b = h["sizes"][rec], h["sizes"][big]
    extra = b["savings_inr"]["p50"] - r["savings_inr"]["p50"]
    more = b["net_cost"] - r["net_cost"]
    d.slide(f"The answer a family gets: buy {rec} kW, not {big} kW", "What the user sees")
    d.text([[("They enter  ", {"bold": True, "color": TEAL}), (f"{h['town']}, {h['units']:.0f} units a month", {})]],
           LEFT, 1.75, 7, 0.35, 17)
    shot = SHOTS / "calculator.png"
    if shot.exists():
        d.picture(shot, LEFT, 2.2, 7.7, 4.4, "SoilSense home calculator")
        d.text("Try it: soilsense-odisha.streamlit.app. Shown with weather-based output, before the adjustment to local bills.", LEFT, 6.66, 7.7, 0.28, 12, SLATE)
    else:
        rows = [["System size", "1 kW", "2 kW", "3 kW"]]
        s = h["sizes"]
        rows.append(["Units a year (8 chances in 10)"] + [f"{float(s[k]['generation_kwh']['p10']):,.0f}–{float(s[k]['generation_kwh']['p90']):,.0f}" for k in (1, 2, 3)])
        rows.append(["Saves a year"] + [inr(s[k]["savings_inr"]["p50"]) for k in (1, 2, 3)])
        rows.append(["Units that earn nothing"] + [f"{s[k]['unpaid_kwh_p50']:,.0f}" for k in (1, 2, 3)])
        rows.append(["Cost after subsidy"] + [inr(s[k]["net_cost"]) for k in (1, 2, 3)])
        rows.append(["Pays back in"] + [f"{s[k]['simple_payback_years'] * 12:.0f} months" for k in (1, 2, 3)])
        d.table(rows, LEFT, 2.35, [2.95, 1.55, 1.55, 1.55], row_h=0.58, size=15)
        d.text("From the SoilSense savings engine: OERC FY2026-27 slabs, 90% credit cap, PM Surya Ghar and Odisha subsidies. "
               "Clean panels, 2010–2024 weather, before the local adjustment learned from bills.", LEFT, 6.05, 7.6, 0.75, 12, SLATE)
    x = 8.75
    d.card(x, 2.25, 3.98, 4.5, DEEP)
    d.text(f"Going from {rec} to {big} kW", x + 0.3, 2.45, 3.4, 0.35, 16, PALE, True)
    d.text(inr(more), x + 0.3, 2.85, 3.4, 0.7, 38, WHITE, True, HEAD)
    d.text("more to pay after subsidy", x + 0.3, 3.55, 3.4, 0.35, 15, PALE)
    d.text(inr(extra), x + 0.3, 4.15, 3.4, 0.7, 38, AMBER, True, HEAD)
    d.text("more saved in a year", x + 0.3, 4.85, 3.4, 0.35, 15, PALE)
    d.text("The larger system hits the 90% cap, so most of its extra units are never paid for.", x + 0.3, 5.5, 3.4, 1.0, 15, WHITE)


def s05_how(d: Deck):
    d.slide("Weather gives the shape; each home's bills give the level", "Technical approach")
    steps = [("Read", "Bills matched to exact days. Hourly NASA weather for 24 towns."),
             ("Physics", "Sun angle, heat, dust and inverter give the units each kW should make."),
             ("Calibrate", "A Bayesian model learns each division's level and how much solar homes use."),
             ("Invert", "Boosted trees turn import, export and past use into units generated."),
             ("Range", "Conformal bands, set per circle, aim to hold 80% of unseen bills."),
             ("Decide", "Re-bill on OERC slabs. Size, savings, payback, fault alerts.")]
    w = 1.82
    for i, (h, b) in enumerate(steps):
        x = LEFT + i * 2.062
        d.card(x, 1.95, w, 2.45, DEEP if h == "Invert" else TINT)
        d.disc(x + 0.18, 2.12, 0.42, label=str(i + 1), size=15)
        d.text(h, x + 0.7, 2.17, 1.1, 0.35, 17, WHITE if h == "Invert" else INK, True)
        d.text(b, x + 0.18, 2.7, w - 0.3, 1.65, 14, PALE if h == "Invert" else SLATE)
        if i < 5:
            d.arrow(x + w + 0.02, 3.0, 0.2, 0.24)
    d.text("Three rules every estimate must obey", LEFT, 4.75, 8, 0.4, 19, INK, True)
    rules = [("Generated ≥ exported", "Nobody exports more than they made."),
             ("Generated ≤ clear sky × 1.1", "No home beats a cloudless month."),
             ("Used = import − export + made", "One solved number fixes the other.")]
    for i, (a, b) in enumerate(rules):
        x = LEFT + i * 4.11
        d.text(a, x, 5.3, 3.95, 0.4, 17, TEAL, True)
        d.text(b, x, 5.72, 3.9, 0.35, 15, SLATE)
    d.text("Stack: Python, pvlib, NumPyro (NUTS), LightGBM, Optuna. Runs on one ordinary laptop, fits offline.", LEFT, 6.4, 11, 0.35, 14, SLATE)


def s06_data(d: Deck):
    f = d.f
    a, hm, bl = f["audit"], f["homes"], f["bills"]
    d.slide(f"{hm['val']} homes were locked away before any model was trained", "Data and validation design")
    parts = [("Train", hm["train"], bl["train"], TEAL, WHITE), ("Validation, sealed", hm["val"], bl["val"], AMBER, INK),
             ("Test, no answers given", hm["test"], bl["test"], GREY, INK)]
    x = LEFT
    for (name, homes, bills, col, ink), w in zip(parts, (6.33, 2.8, 2.8)):
        d.card(x, 1.95, w, 1.1, col)
        d.text(name, x + 0.2, 2.08, w - 0.3, 0.35, 16, ink, True)
        d.text(f"{homes:,} homes · {bills:,} bills", x + 0.2, 2.5, w - 0.3, 0.35, 15, ink)
        x += w + 0.1
    seal = facts.seal_sentence(f)
    d.text("How we kept it honest", LEFT, 3.45, 5.5, 0.4, 19, INK, True)
    d.text([seal, "Every fold is split by home, so a home never helps to predict itself.",
            "The generation reading is a training label only, never an input.",
            "We rehearsed on held-back training homes first, so a bug could not cost us the one look."],
           LEFT, 3.95, 5.5, 2.75, 16, SLATE, gap=8)
    d.text("What the audit found in the bills", 6.75, 3.45, 5.9, 0.4, 19, INK, True)
    lg = a["H7_billing"].get("long_gap_bill_share")
    ratio = a["H7_billing"].get("long_gap_import_over_normal_import")
    rows = [["Finding", "Share", "What we did"],
            ["Homes with capacity recorded as 0", pct(a["H4_capacity"]["pack_zero_share"], 0), "Used load or peak export"],
            ["Bills after a skipped month", pct(lg, 1), "Billed the true gap" if (ratio or 0) > 1.4 else "Capped the period"],
            ["Post-install bills with no solar reading", pct(a["H1_install"]["zero_generation_after_install_share"], 1), "Left out of training"],
            ["Exported units within units generated", pct(a["H2_export_vs_generation"]["export_le_generation_share"], 1), "Used as a hard floor"]]
    d.table(rows, 6.75, 3.98, [3.0, 0.88, 2.1], row_h=0.52, size=14)


def s07_results(d: Deck):
    f = d.f
    w3, w0 = f["wape"]["M3_full"], f["wape"]["M0_thumb"]
    d.slide(f"On unseen homes we miss by {pct(w3)}; the thumb rule by {pct(w0)}", "Technical performance")
    lad = f["ladder"]
    d.chart(XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.85, 6.1, 4.5, [k for k, _ in lad], [("Error", [x for _, x in lad])], [GREY], fmt="0.0%",
            point_colors=[AMBER if i == 0 else (TEAL if i == len(lad) - 1 else GREY) for i in range(len(lad))], gap=35,
            title=f"Monthly error (WAPE), {f['homes']['val']} sealed homes", size=13)
    d.text(f"SoilSense 90% interval: {pct(f['ci'][0])} to {pct(f['ci'][1])}, from 1,000 resamples of whole homes. "
           f"{f['v']['post_install_rows']:,} bills after installation.", LEFT, 6.4, 5.9, 0.55, 12, SLATE)
    met = sum(p["met"] for p in f["promises"])
    d.text(f"What we promised in Stage 1: {met} of {len(f['promises'])} met", 6.95, 1.9, 5.8, 0.4, 18, INK, True)
    rows = [["Promise", "Target", "Result", ""]] + [[p["promise"], p["target"], p["result"], "Met" if p["met"] else "Missed"] for p in f["promises"]]
    d.table(rows, 6.95, 2.42, [2.75, 1.3, 0.95, 0.8], row_h=0.6, size=13, status_col=3)


def s08_ranges(d: Deck):
    f = d.f
    v = f["v"]
    d.slide(f"{pct(f['picp'], 0)} of unseen bills fall inside our 8-in-10 range", "Technical performance")
    seg = [r for r in v["segments"]["capacity_band"] if r["M3_full"] is not None]
    d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.8, 6.2, 2.75, [r["segment"] for r in seg],
            [("Thumb rule", [r["M0_thumb"] for r in seg]), ("SoilSense", [r["M3_full"] for r in seg])], [AMBER, TEAL], legend=True,
            title="Error by system size", gap=55)
    hard = facts.hard_tests(f)
    if hard:
        d.text("Harder tests, on training homes", LEFT, 4.62, 6, 0.35, 17, INK, True)
        d.table([["Error on", "Bills", "SoilSense", "Physics", "Thumb rule"]]
                + [[h["test"], f"{h['bills']:,}", pct(h["model"]), pct(h["physics"]), pct(h["thumb"])] for h in hard],
                LEFT, 5.05, [2.6, 0.7, 1.0, 0.85, 1.05], row_h=0.46, size=13)
        n = f["deep"]["new_division"]
        d.text(f"New divisions: better than physics alone in {n['beats_physics_in']} of {n['divisions']}, than the thumb rule in {n['beats_thumb_in']}.",
               LEFT, 6.5, 6.1, 0.3, 12, SLATE)
    else:
        circ = [r for r in v["segments"]["circle"] if r["M3_full"] is not None]
        names = [" ".join(r["segment"].replace("Electrical Circle", "").replace(",", " ").replace("-", "").split()) for r in circ]
        d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 4.6, 6.2, 2.35, names,
                [("Thumb rule", [r["M0_thumb"] for r in circ]), ("SoilSense", [r["M3_full"] for r in circ])], [AMBER, TEAL], title="Error by circle", gap=55)
    h, z = v["home_level"], v["sizing_agreement"]
    x = 7.15
    stats = [(pct(h["within_10pct_M3"], 0), f"of homes: total within 10% of the meter. Thumb rule: {pct(h['within_10pct_M0'], 0)}."),
             (pct(z["exact_agreement"], 0), f"same size by the 90% rule as from the true meter. Within 1 kW: {pct(z['within_1kw'], 0)}.")]
    if hard:
        r = f["deep"]["rupees"]
        stats.append((f"₹{r['model']['median_abs']:.0f}", f"typical error in a month's saving. Thumb rule: ₹{r['thumb']['median_abs']:.0f}."))
    step = 5.58 / len(stats)
    for i, (big, small) in enumerate(stats):
        d.stat(x + i * step, 1.9, step - 0.25, big, small, size=36, h=1.35)
    d.card(x, 4.3, 5.58, 2.5)
    worst = max(seg, key=lambda r: r["M3_full"])
    d.text("What fell short, and where it is weaker" if facts.misses(f) else "Where it is weaker", x + 0.25, 4.48, 5, 0.35, 17, INK, True)
    first = next((r for r in v["segments"]["since_install"] if r["segment"].startswith("first")), None)
    miss = facts.misses(f)
    lines = [f"{m['gap']} {m['meaning']}" for m in miss[:2]]
    lines.append(f"By size, the largest error is on {worst['segment']} systems ({pct(worst['M3_full'])}).")
    src = {r["segment"]: r["M3_full"] for r in v["segments"]["kwp_source"]}
    other = [r for r in v["segments"]["kwp_source"] if r["segment"] != "recorded"]
    if "recorded" in src and other:
        n = sum(r["rows"] for r in other)
        lines.append(f"Capacity recorded: {pct(src['recorded'])} error. Worked out by us: {pct(sum(r['M3_full'] * r['rows'] for r in other) / n)}.")
    if first:
        lines.append(f"The first, part-month bill after installation: {pct(first['M3_full'])}.")
    lines.append(f"Range coverage, 90% interval: {pct(f['picp_ci'][0], 0)} to {pct(f['picp_ci'][1], 0)}.")
    d.text(lines[:4], x + 0.25, 4.88, 5.1, 1.85, 13 if miss else 15, SLATE, gap=3)


def s09_new(d: Deck):
    f = d.f
    h = f["home"]["sizes"]
    d.slide("What is new: we read solar output from bills that never show it", "Innovation")
    items = [("Bills solved inside physical limits", "Each estimate must sit between the units exported and what a cloudless sky could give. A learned model alone has no such floor or ceiling.",
              f"Limits corrected {pct(f['clipped'])} of unseen bills"),
             ("Old bills show solar used at home", "Bills from before the panels show what a home normally uses. The change afterwards shows the solar it used itself, which no meter on the bill records.",
              facts.baseline_sentence(f)),
             ("Size to use, not to roof", "The usual advice is the biggest system the roof can hold. Ours stops where a bigger one no longer pays for itself.",
              f"At 250 units, 3 kW saves {inr(h[3]['savings_inr']['p50'] - h[2]['savings_inr']['p50'])} a year more than 2 kW and costs {inr(h[3]['net_cost'] - h[2]['net_cost'])} more")]
    for i, (a, b, e) in enumerate(items):
        x = LEFT + i * 4.11
        d.card(x, 1.95, 3.91, 3.45)
        d.disc(x + 0.25, 2.15, 0.46, label=str(i + 1))
        d.text(a, x + 0.85, 2.13, 2.9, 0.62, 17, INK, True, anchor=MSO_ANCHOR.MIDDLE)
        d.text(b, x + 0.25, 2.88, 3.45, 1.5, 14, SLATE)
        d.text(e, x + 0.25, 4.42, 3.45, 0.9, 14, TEAL, True)
    d.card(LEFT, 5.65, WIDE, 1.15, DEEP)
    d.text("We tested our own work too", LEFT + 0.3, 5.8, 2.5, 0.8, 17, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
    both = [t for t in (facts.challenge_sentence(f), facts.bayes_sentence(f)) if t]
    d.text(both, LEFT + 3.2, 5.74, 8.7, 1.0, 13 if len(both) > 1 else 15, PALE, anchor=MSO_ANCHOR.MIDDLE, gap=3)


def s10_desk(d: Deck):
    f = d.f
    al, tw = f["v"]["alerts"], f["twin_alerts"]
    d.slide("The solar desk sees faults and next month's export early", "Impact and scalability")
    fc = f["forecast"]
    rows = sorted(fc["by_division"], key=lambda r: -r["exp_p50"])[:8]
    shot = SHOTS / "discom.png"
    if shot.exists():
        d.picture(shot, LEFT, 1.9, 6.9, 4.9, "SoilSense DISCOM desk")
    else:
        d.chart(XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.85, 6.6, 4.5, short_divs([r["division"] for r in rows]),
                [("Export", [r["exp_p50"] / 1000 for r in rows])], [TEAL], fmt="0.0", gap=40, size=13,
                title=f"Rooftop export expected in {MONTHS[fc['month'] - 1]}, thousand units (P50)")
        d.text(f"Homes in the released sample only. {'Top eight divisions. ' if len(rows) == 8 else ''}Groups under five homes are not shown. "
               "The desk also gets P10 and P90.", LEFT, 6.4, 6.4, 0.55, 12, SLATE)
    x = 7.5
    d.text("Two-step fault alerts", x, 1.9, 5.2, 0.4, 19, INK, True)
    for i, (n, b) in enumerate((("Watch", "One bill 25% below the home's own earlier level, after allowing for the weather."),
                                ("Alert", "Two such bills in a row. A person calls the home or vendor."))):
        y = 2.45 + i * 0.85
        d.disc(x, y + 0.06, 0.3, AMBER if i == 0 else RED)
        d.text([[(n + ".  ", {"bold": True, "color": INK}), (b, {})]], x + 0.45, y, 4.75, 0.7, 15, SLATE)
    d.card(x, 4.3, 5.23, 1.45)
    d.text(f"{al['homes_on_watch']} on watch, {al['homes_flagged']} on alert", x + 0.25, 4.45, 4.8, 0.45, 22, TEAL, True, HEAD)
    d.text(f"among {al['homes_checked']} sealed homes. Whether each is a real fault needs a site check, which the data cannot give.",
           x + 0.25, 4.98, 4.75, 0.65, 14, SLATE)
    w, a2 = tw["watch"], tw["alert"]
    d.text(f"Tested on simulated homes with planted faults ({tw['homes']} homes, {tw['faulty_homes']} faults): watch caught {w['true_positive']} with "
           f"{w['false_positive']} false alarms; alert caught {a2['true_positive']} with {a2['false_positive']}.", x, 5.95, 5.2, 0.85, 14, SLATE)


def s11_impact(d: Deck):
    im = d.f["business"]["impact"]
    d.slide("Right-sizing 10,000 homes a year would save them ₹22 crore", "Impact and scalability")
    cols = [("₹22 crore", "saved by families a year", ["10,000 homes a year choose 2 kW instead of 3 kW", "Each pays ₹22,000 less after subsidy",
             "Public subsidy also falls ₹28,000 a home, ₹28 crore in all"]),
            (f"{round(im['energy']['value_mwh'], -2):,.0f} MWh", "of new solar a year", ["5,000 extra homes go ahead because they trust the number", "2 kW each",
             "1,281 units per kW a year (Bhubaneswar, 2019–2024 weather)"]),
            (f"{im['time']['value_hours_per_week']:.0f} hours", "of solar-desk time a week", ["2,000 queries and disputes a year avoided", "40 minutes each",
             "Time goes to fault calls instead"])]
    assert im["money"]["value_inr_crore"] == 22.0
    for i, (big, what, ass) in enumerate(cols):
        x = LEFT + i * 4.11
        d.card(x, 1.95, 3.91, 3.75, DEEP if i == 0 else TINT)
        dark = i == 0
        d.text(big, x + 0.28, 2.12, 3.5, 0.75, 38, AMBER if dark else TEAL, True, HEAD)
        d.text(what, x + 0.28, 2.88, 3.4, 0.35, 16, WHITE if dark else INK, True)
        d.text("Assumes", x + 0.28, 3.42, 3.4, 0.3, 13, PALE if dark else TEAL, True)
        d.text(ass, x + 0.28, 3.74, 3.4, 1.85, 15, PALE if dark else SLATE, gap=6)
    d.text("These are targets, not results. The number of homes and queries is assumed; the rupees and units per home come from the tariff, "
           "the subsidy rules and our physics. The pilot measures all three.", LEFT, 5.98, WIDE, 0.75, 15, SLATE)


def s12_business(d: Deck):
    c = d.f["business"]["cases"]
    b = c["base"]
    d.slide(f"A ₹9 lakh build pays back in {b['payback_months']:.0f} months if all four join", "Economic viability")
    d.chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.85, 6.6, 3.35, ["Build (8 weeks)", "Year 1", "Year 2", "Year 3"],
            [("Cost", b["cost"]), ("Revenue", b["revenue"])], [GREY, TEAL], fmt="0", legend=True, title="₹ lakh, our company", size=13)
    rows = [["If", "Return over 3 years", "Payback"]]
    for k, label in (("base", "All four join from year 2"), ("late", "Three join a year late"), ("two_only", "Only two ever join")):
        pb = c[k]["payback_months"]
        rows.append([label, f"{100 * c[k]['roi_3yr']:+.0f}%", f"{pb:.0f} months" if pb else "Not in 3 years"])
    d.table(rows, LEFT, 5.35, [2.9, 1.9, 1.6], row_h=0.36, size=14)
    x = 7.5
    d.block(x, 1.95, 5.23, 1.5, "Who pays", "The DISCOM: ₹12 lakh a year each. MNRE pays it 5–10% of cost on rooftop capacity above its target, so more finished installs earn it money.", size=14)
    d.block(x, 3.62, 5.23, 1.5, "What it buys", "The calculator, the solar desk view, fault alerts and export forecasts. Households always use it free.", size=14)
    d.block(x, 5.29, 5.23, 1.5, "What it costs to run", f"One small CPU server, about ₹5,000 a month. No GPU, no paid data. Base case IRR {pct(b['irr'], 0)}.", size=14)


def s13_adoption(d: Deck):
    d.slide("One DISCOM first, then the same code for all four", "Adoption readiness")
    ph = [("Weeks 1–8", "Build with TPCODL", "Calculator and desk on its released bills. Tested with real applicants: time taken and questions asked."),
          ("First summer", "Pilot, with a comparison", "One circle uses it, one does not. We compare applications finished, size chosen and disputes."),
          ("Year 2", "All four DISCOMs", "Weather physics already covers any Odisha town. Each DISCOM's own bills set its local level.")]
    for i, (when, h, b) in enumerate(ph):
        x = LEFT + i * 4.19
        d.card(x, 1.95, 3.75, 2.2)
        d.text(when, x + 0.25, 2.1, 3.2, 0.32, 15, TEAL, True)
        d.text(h, x + 0.25, 2.43, 3.3, 0.38, 18, INK, True)
        d.text(b, x + 0.25, 2.88, 3.25, 1.2, 14, SLATE)
        if i < 2:
            d.arrow(x + 3.82, 2.9, 0.3, 0.3)
    d.text("A Monday at the solar desk", LEFT, 4.5, 6, 0.4, 19, INK, True)
    d.text(["Open the alert list. Call the homes on alert, watch the rest.", "Send planning the export forecast for each sub-division.",
            "Check a bill query against what that weather should have made.", "Point new applicants to the calculator before they get a quote."],
           LEFT, 4.98, 5.7, 1.85, 15, SLATE, gap=5)
    d.text("Works with what a DISCOM already has", 6.9, 4.5, 6, 0.4, 19, INK, True)
    d.text(["Input: the monthly billing export it already produces.", "No new meters, no change to the billing system.",
            "Tariff, cap and subsidy sit in one dated file. If OERC pays for surplus under its August 2026 draft, one edit re-ranks every size."],
           6.9, 4.98, 5.8, 1.85, 15, SLATE, gap=5)


def s14_trust(d: Deck):
    dry = facts.dust_sentence(d.f)
    d.slide("Built so that a wrong answer is visible and a person decides", "Security, privacy and responsible AI", dark=True)
    cols = [("Data stays home", ["Bills never leave team machines and never go to an outside service. Only town coordinates do.",
                                 "Automatic checks block data files, consumer numbers and keys from the code repository.",
                                 "The app shows groups of five homes or more. Household inputs are not stored."]),
            ("People decide", ["An alert starts a phone call. It never cuts supply or changes a bill.",
                               "Every answer is a range with its sources and dates.",
                               "The model card lists what it is for and what it must not be used for."]),
            ("Known limits", ["Weather is per town. A newly shaded roof looks like a fault.",
                              dry,
                              "The bills carry no rupee amounts, so savings are checked against the tariff order, not real bills."])]
    for i, (h, items) in enumerate(cols):
        x = LEFT + i * 4.11
        d.card(x, 1.95, 3.91, 3.55, "134E4B")
        d.text(h, x + 0.28, 2.13, 3.3, 0.4, 19, AMBER, True)
        d.text(items, x + 0.28, 2.65, 3.4, 2.75, 15, WHITE, gap=8)
    d.text("What we ask for", LEFT, 5.8, 3, 0.4, 19, AMBER, True)
    d.text("One TPCODL circle, its monthly billing export, and eight weeks. We bring a model already scored on homes it had never seen, "
           "and we will publish the pilot's result either way.", LEFT + 2.4, 5.8, 9.6, 0.85, 17, WHITE)


SLIDES = [s01_title, s02_problem, s03_odisha, s04_user, s05_how, s06_data, s07_results, s08_ranges, s09_new, s10_desk,
          s11_impact, s12_business, s13_adoption, s14_trust]


def export(pptx: Path, pdf: Path, png: Path | None = None) -> list[str]:
    shell = "pwsh" if subprocess.run(["where", "pwsh"], capture_output=True).returncode == 0 else "powershell"
    cmd = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(Path(__file__).with_name("export_pdf.ps1")), str(pptx), str(pdf)]
    r = subprocess.run(cmd + ([str(png)] if png else []), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("PowerPoint export failed: " + r.stderr[-400:])
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--png", action="store_true", help="also save slide images (synthetic only)")
    a = ap.parse_args()
    f = facts.load("synthetic" if a.synthetic else "real")
    d = Deck(f)
    for fn in SLIDES:
        fn(d)
    for s in d.p.slides:
        for el in s._element.iter(qn("a:rPr")):
            el.set("lang", "en-IN")
    out = PKG_ROOT / "build"
    out.mkdir(exist_ok=True)
    name = "SYNTHETIC_layout_test_deck" if a.synthetic else "CodersnextDoor_Stage2_P5"
    pptx, pdf = out / f"{name}.pptx", out / f"{name}.pdf"
    d.p.save(pptx)
    lines = export(pptx, pdf, out / "slides" if a.png and a.synthetic else None)
    problems = [ln for ln in lines if ln.startswith(("OVERFLOW", "OFFSLIDE"))]
    mb = os.path.getsize(pdf) / 1e6
    print(f"deck: {len(SLIDES)} slides, {mb:.1f} MB (limit 15), layout problems: {len(problems)}")
    for ln in problems:
        print("  " + ln)
    return 3 if problems or mb > 15 else 0      # 3: built, but the layout needs a look


if __name__ == "__main__":
    sys.exit(main())
