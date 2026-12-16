"""Generate the iconset and two Finder backing scales without system fonts."""
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

out = Path(sys.argv[1])
icons = out / "OXEArcade.iconset"
icons.mkdir(exist_ok=True)
night, green = "#0B0D12", "#65F6AD"

# Render at double the largest size so even the transparent corners antialias.
mask = Image.new("L", (2048, 2048))
draw = ImageDraw.Draw(mask)
draw.rounded_rectangle((88, 88, 1960, 1960), 424, fill=255)
face = Image.new("RGB", mask.size, night)
mark = Image.new("L", mask.size)
draw = ImageDraw.Draw(mark)
draw.line([(1500, 796), (1500, 508), (508, 508), (508, 1500),
           (780, 1500)], fill=255, width=148, joint="curve")
for i in range(3):
    x = 910 + i * 262
    draw.rectangle((x, 1260 - i * 174, x + 148, 1574), fill=255)
face.paste("#154634", mask=mark.filter(ImageFilter.GaussianBlur(91)))
face.paste(green, mask=mark)
face.putalpha(mask)
for pt in (16, 32, 128, 256, 512):
    for scale, suffix in ((1, ""), (2, "@2x")):
        face.resize((pt * scale,) * 2, Image.Resampling.LANCZOS).save(
            icons / f"icon_{pt}x{pt}{suffix}.png")
subprocess.run(["iconutil", "-c", "icns", str(icons)], check=True)

# Five-column dot matrix header, defined as seven-bit columns.
glyphs = {
    "O": (62, 65, 65, 65, 62), "X": (99, 20, 8, 20, 99),
    "E": (127, 73, 73, 73, 65), " ": (0,) * 5,
    "A": (126, 9, 9, 9, 126), "R": (127, 9, 25, 41, 70),
    "C": (62, 65, 65, 65, 34), "D": (127, 65, 65, 65, 62),
}
bg = out / ".background"
bg.mkdir(exist_ok=True)
for s, suffix in ((1, ""), (2, "@2x")):
    image = Image.new("RGB", (680*s, 420*s), night)
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((14*s, 14*s, 666*s, 406*s), 18*s,
                        outline="#2B3340", width=s)
    for i, char in enumerate("OXE ARCADE"):
        for col, bits in enumerate(glyphs[char]):
            for row in range(7):
                if bits & (1 << row):
                    x, y = 239 + i*21 + col*3, 59 + row*3
                    d.rectangle((x*s, y*s, (x+3)*s-1, (y+3)*s-1), "#F1F4F7")
    for x in range(264, 412, 18):
        d.line((x*s, 218*s, (x+9)*s, 218*s), green, 3*s)
    d.line([(402*s, 205*s), (416*s, 218*s), (402*s, 231*s)], green, 3*s)
    image.save(bg / f"dmg-background{suffix}.png")
