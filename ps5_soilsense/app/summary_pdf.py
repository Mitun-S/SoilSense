"""One page a household can carry to its PM Surya Ghar application. Name and consumer number are left blank on purpose."""
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from soilsense.facts import inr
from soilsense.pdf_fonts import fonts


def build(a: dict, roof_sqft: float) -> bytes:
    fonts()
    k, buf = a["recommended_kw"], io.BytesIO()
    s = a["sizes"][k]
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle("SoilSense summary")
    y = A4[1] - 25 * mm

    def line(label: str, value: str, blank: bool = False) -> None:
        nonlocal y
        c.setFont("Body", 11)
        c.setFillColor(colors.HexColor("#475569"))
        c.drawString(20 * mm, y, label)
        c.setFont("Body-Bold", 11)
        c.setFillColor(colors.HexColor("#12312F"))
        if blank:
            c.line(85 * mm, y - 1, 185 * mm, y - 1)
        c.drawString(85 * mm, y, value)
        y -= 9 * mm

    def head(text: str, size: int = 13) -> None:
        nonlocal y
        y -= 3 * mm
        c.setFont("Body-Bold", size)
        c.setFillColor(colors.HexColor("#0F766E"))
        c.drawString(20 * mm, y, text)
        y -= 9 * mm

    head("Rooftop solar summary", 20)
    head("Fill in by hand")
    line("Name", "", True)
    line("Electricity consumer number", "", True)
    line("DISCOM and sub-division", "", True)
    head("For the PM Surya Ghar application")
    line("Nearest town", a["town"].replace("_", " ").title())
    line("Units used in a usual month", f"{a['units']:.0f}")
    line("Roof without shade", f"{roof_sqft:,.0f} sq ft")
    line("System size to apply for", f"{k} kW")
    head("What to expect in a year")
    line("Units made", f"{float(s['generation_kwh']['p10']):,.0f} to {float(s['generation_kwh']['p90']):,.0f}, most likely {s['generation_kwh']['p50']:,.0f}")
    line("Saved on the bill", f"{inr(s['savings_inr']['p10'])} to {inr(s['savings_inr']['p90'])}, most likely {inr(s['savings_inr']['p50'])}")
    line("Price before subsidy (assumed)", inr(s["installed_cost"]))
    line("Subsidy", inr(s["subsidy"]) + ("" if a["state_subsidy"] else " (central only)"))
    line("You pay", inr(s["net_cost"]))
    head("Ask the vendor")
    c.setFont("Body", 11)
    c.setFillColor(colors.HexColor("#12312F"))
    for q in ("What will it make in July, not only in April?", "Is this size within 90% of what I use in a year?",
              "Who answers if output drops, and how soon?"):
        c.drawString(20 * mm, y, "•  " + q)
        y -= 7 * mm
    c.setFont("Body", 9)
    c.setFillColor(colors.HexColor("#475569"))
    c.drawString(20 * mm, 18 * mm, "SoilSense estimate, not a quote. OERC FY2026-27 tariff, 90% credit limit, PM Surya Ghar and Odisha subsidy rules.")
    c.save()
    return buf.getvalue()
