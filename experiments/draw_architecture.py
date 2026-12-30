"""Draw docs/architecture.png.

    python experiments/draw_architecture.py docs/architecture.png
"""
import sys
from PIL import Image, ImageDraw, ImageFont
W, H = 2000, 1040
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
F = "C:/Windows/Fonts/"
h = ImageFont.truetype(F + "segoeuib.ttf", 34); t = ImageFont.truetype(F + "segoeuib.ttf", 27); s = ImageFont.truetype(F + "segoeui.ttf", 22)
INK, MUTED, LINE = "#0f172a", "#475569", "#94a3b8"
def box(x, y, w, ht, title, lines, fill, edge):
    d.rounded_rectangle([x, y, x + w, y + ht], 16, fill=fill, outline=edge, width=3)
    d.text((x + 20, y + 14), title, font=t, fill=INK)
    for i, l in enumerate(lines): d.text((x + 20, y + 56 + i * 30), l, font=s, fill=MUTED)
def arrow(x1, y1, x2, y2):
    d.line([x1, y1, x2, y2], fill=LINE, width=5)
    d.polygon([(x2, y2), (x2 - 16, y2 - 9), (x2 - 16, y2 + 9)], fill=LINE)
for x, label in ((40, "1. Public data"), (540, "2. Models"), (1040, "3. Decisions"), (1540, "4. Officer screen")):
    d.text((x, 30), label, font=h, fill=INK)
box(40, 100, 420, 150, "Monitors", ["PM2.5, PM10, NO, NO₂, SO₂,", "CO, wind (CPCB via OpenAQ)"], "#eff6ff", "#3b82f6")
box(40, 280, 420, 150, "Weather", ["ERA5 and forecasts as issued", "CAMS (Open-Meteo)"], "#eff6ff", "#3b82f6")
box(40, 460, 420, 150, "Coming from outside", ["Upwind monitors (Punjab, Haryana)", "VIIRS satellite fires"], "#eff6ff", "#3b82f6")
box(40, 640, 420, 150, "City layers", ["OpenStreetMap roads and sites,", "schools, hospitals, wards"], "#eff6ff", "#3b82f6")
box(540, 140, 420, 190, "Forecaster", ["Linear + LightGBM, +1 to +72 h", "Conformal ranges", "1 km map from monitors"], "#f0fdf4", "#16a34a")
box(540, 380, 420, 160, "Next-day warnings", ["Very poor watch,", "severe watch and warning"], "#f0fdf4", "#16a34a")
box(540, 590, 420, 190, "Source model", ["Monotone trees on tracers:", "dust, traffic, SO₂, burning", "Range from 20 resamples"], "#f0fdf4", "#16a34a")
box(1040, 140, 420, 170, "Warnings by station", ["Who will have a bad day,", "with advisories in 7 languages"], "#fff7ed", "#ea580c")
box(1040, 380, 420, 160, "Why, right now", ["Pollutant patterns and", "city-wide background"], "#fff7ed", "#ea580c")
box(1040, 590, 420, 190, "Inspection list", ["Satellite fires, then sites beside", "a monitor showing their sign;", "wind and nearby schools"], "#fff7ed", "#ea580c")
box(1540, 140, 420, 640, "One screen", ["What is coming", "Why", "Where to send someone", "What happened", "", "Case: open → assigned", "→ visited → closed,", "each step timed", "", "Field note from the", "recorded numbers", "", "How far to trust it:", "measured accuracy and", "limits"], "#f8fafc", "#0f172a")
for y, to in ((175, 215), (355, 290), (535, 460), (715, 685)): arrow(465, y, 530, to)
for y in (230, 460, 685): arrow(965, y, 1030, y); arrow(1465, y, 1530, y)
d.rounded_rectangle([40, 850, 1960, 1000], 16, fill="#f1f5f9")
d.text((60, 868), "Checks kept beside the system", font=t, fill=INK)
d.text((60, 912), "Forecasts and warnings against simple baselines  ·  patterns against the HTAP emission inventory  ·  past GRAP orders against areas outside NCR", font=s, fill=MUTED)
d.text((60, 946), "React screen and FastAPI container, deployed together on Vercel; cases in SQLite. Data is replayed from an archive: no live feed.", font=s, fill=MUTED)
img.save(sys.argv[1]); print("ok")
