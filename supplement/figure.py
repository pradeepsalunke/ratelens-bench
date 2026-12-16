"""Optional figure. Run after analyze.py. Requires reportlab."""

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import csv
from pathlib import Path

p = Path(__file__).resolve().parent
with (p / "risk-coverage.csv").open() as f:
    data = list(csv.DictReader(f))
W = 476
H = 224
c = Canvas(str(p / "risk-coverage.pdf"), pagesize=(W, H), invariant=1)
c.setTitle("Selective risk versus coverage")
c.setAuthor("Research artifact")
ink = "#192F3E"
muted = "#425665"


def text(x, y, s, col=ink, b=False, size=9, align="left"):
    c.setFillColor(HexColor(col))
    c.setFont("Helvetica-Bold" if b else "Helvetica", size)
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[
        align
    ](x, y, s)


def line(x, y, x2, y2, color, thick=0.5):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(thick)
    c.line(x, y, x2, y2)


both = [
    ("coder32_judge", "32B judge", "#A44F17", True),
    ("qwen30_judge", "30B judge", "#2C467A", False),
    ("qwen30_split", "30B split", "#00685D", False),
]
hybrids = [
    ("qwen_signed", "4B base", "#864480", True),
    ("qwen30_guard", "30B guard", "#926710", False),
    ("qwen30_signed", "30B base", "#00685D", False),
]
for panel, methods in enumerate([both, hybrids]):
    x = 31 + panel * 241
    y = 36
    w = 188
    h = 136
    text(
        x,
        209,
        ["Direct judges", "Extraction with signed checks"][panel],
        b=True,
        size=11,
    )
    tx = x
    for method, name, color, dashed in methods:
        c.setDash([3, 1.4] if dashed else [])
        line(tx, 193, tx + 10, 193, color, 1.6)
        c.setDash([])
        text(tx + 13, 190, name, muted, size=8.5)
        tx += 13 + c.stringWidth(name, "Helvetica", 8.5) + 9
    for v in (0, 25, 50, 75, 100):
        yy = y + h * v / 100
        line(x, yy, x + w, yy, "#CAD4D7")
        text(x - 5, yy - 3, str(v if not panel else v*16//100), muted, size=8.5, align="right")
        xx = x + w * v / 100
        text(xx, y - 13, str(v), muted, size=8.5, align="center")
    line(x, y, x, y + h, "#899CA3")
    line(x, y, x + w, y, "#899CA3")
    text(x + w / 2, 5, "Coverage (%)", align="center")
    c.saveState()
    c.translate(x - 22, y + h / 2)
    c.rotate(90)
    text(0, 0, "Risk (%)", align="center")
    c.restoreState()
    for method, name, color, dashed in methods:
        d = [r for r in data if r["method"] == method]
        pts = [(x + w * float(r["coverage"]), y + h * float(r["risk"])/(0.16 if panel else 1)) for r in d]
        z = c.beginPath()
        z.moveTo(*pts[0])
        for pt in pts[1:]:
            z.lineTo(*pt)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(1.25)
        c.setDash([3, 1.5] if dashed else [])
        c.drawPath(z, stroke=1, fill=0)
        c.setDash([])
        c.setFillColor(HexColor(color))
        c.circle(*pts[-1], 2.25, stroke=0, fill=1)
c.showPage()
c.save()
