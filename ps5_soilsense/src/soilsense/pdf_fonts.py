"""A PDF font that has the rupee sign: Calibri on Windows, else the DejaVu Sans files shipped in fonts/."""
from __future__ import annotations

from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

WINDOWS = Path("C:/Windows/Fonts")
SHIPPED = Path(__file__).parent / "fonts"      # a web host has no Calibri, and the app does not install matplotlib


def fonts() -> tuple[str, str]:
    for reg, bold in ((WINDOWS / "calibri.ttf", WINDOWS / "calibrib.ttf"),
                      (SHIPPED / "DejaVuSans.ttf", SHIPPED / "DejaVuSans-Bold.ttf")):
        if reg.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont("Body", str(reg)))
            pdfmetrics.registerFont(TTFont("Body-Bold", str(bold)))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
            return "Body", "Body-Bold"
    raise RuntimeError("no font with the rupee sign found")
