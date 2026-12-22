"""A PDF font that has the rupee sign: Calibri on Windows, DejaVu Sans elsewhere."""
from __future__ import annotations

from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def fonts() -> tuple[str, str]:
    win = Path("C:/Windows/Fonts")
    pairs = [(win / "calibri.ttf", win / "calibrib.ttf")]
    try:
        import matplotlib
        d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pairs.append((d / "DejaVuSans.ttf", d / "DejaVuSans-Bold.ttf"))
    except ImportError:
        pass
    for reg, bold in pairs:
        if reg.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont("Body", str(reg)))
            pdfmetrics.registerFont(TTFont("Body-Bold", str(bold)))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
            return "Body", "Body-Bold"
    raise RuntimeError("no font with the rupee sign found")
