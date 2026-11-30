"""Draw build/icon.ico (same face as dumbbot/web/icon.svg)."""
from pathlib import Path

from PIL import Image, ImageDraw

S = 8
img = Image.new("RGBA", (64 * S, 64 * S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)


def dot(x, y, r, fill):
    d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=fill)


d.rounded_rectangle([4 * S, 6 * S, 60 * S, 58 * S], 18 * S, fill="#ffd23f")
d.rounded_rectangle([11 * S, 14 * S, 53 * S, 50 * S], 12 * S, fill="#1d1a2f")
dot(25, 29, 8, "#fff")
dot(42, 30, 6, "#fff")
dot(27, 31, 3.5, "#1d1a2f")
dot(40, 28, 2.8, "#1d1a2f")
d.chord([24 * S, 37 * S, 40 * S, 48 * S], 0, 180, fill="#ff6b6b")
out = Path(__file__).resolve().parent.parent / "build" / "icon.ico"
out.parent.mkdir(exist_ok=True)
img.resize((256, 256), Image.LANCZOS).save(out, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
