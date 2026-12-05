"""Draw the GhostCoat app icon: a bedsheet ghost wearing a coat, as pixel art
on the app's blue gradient with a glass reflection. Writes ghostcoat_icon.png
(1024 px) next to this script.  Run: .venv/bin/python icon/make_icon.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# . empty  W sheet  S sheet shade  E eye hole  C coat  L lapel  D placket  B button
GHOST = """
.......WWWWWW.......
.....WWWWWWWWWW.....
....WWWWWWWWWWWW....
...WWWWWWWWWWWWWW...
..WWWWWWWWWWWWWWWS..
..WWWWEEWWWWEEWWWS..
..WWWWEEWWWWEEWWWS..
..WWWWWWWWWWWWWWWS..
..WWWWWWWWWWWWWWWS..
..CCCCWWWWWWWWCCCC..
.CCCCCLWWWWWWLCCCCC.
.CCCCCCLWWWWLCCCCCC.
.CCCCCCCLWWLCCCCCCC.
.CCCCCCCCLLCCCCCCCC.
.CCCCCCCCDBCCCCCCCC.
.CCCCCCCCDCCCCCCCCC.
.CCCCCCCCDBCCCCCCCC.
.CCCCCCCCDCCCCCCCCC.
.WCCCCCCCDCCCCCCCCS.
.WWWWWWWWWWWWWWWWSS.
.WWW.WWWW..WWWW.WWS.
..W...WW....WW...W..
"""
COLORS = {
    "W": (236, 242, 255), "S": (196, 208, 236), "E": (16, 24, 58),
    "C": (34, 40, 58), "L": (64, 74, 102), "D": (20, 24, 36), "B": (232, 190, 92),
}
TOP, BOTTOM = (0, 107, 255), (0, 15, 127)  # the app's default gradient
SIZE = 1024


def main():
    rows = [r for r in GHOST.strip().splitlines()]
    gh, gw = len(rows), len(rows[0])
    assert all(len(r) == gw for r in rows), "ragged pixel map"

    # Rounded-square plate with the vertical gradient.
    t = np.linspace(0, 1, SIZE)[:, None, None]
    grad = np.array(TOP) + (np.array(BOTTOM) - np.array(TOP)) * t
    plate = Image.fromarray(np.broadcast_to(grad, (SIZE, SIZE, 3)).astype(np.uint8)).convert("RGBA")
    margin, radius = 100, 185
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).rounded_rectangle((margin, margin, SIZE - margin, SIZE - margin), radius, fill=255)

    # Ghost: one pixel-art cell = `cell` px, crisp edges, with a soft glow behind.
    cell = 30
    sprite = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in COLORS:
                sprite.putpixel((x, y), COLORS[ch] + (255,))
    sprite = sprite.resize((gw * cell, gh * cell), Image.NEAREST)
    ox, oy = (SIZE - sprite.width) // 2, (SIZE - sprite.height) // 2 + 20
    glow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    glow.paste((150, 190, 255, 120), (ox, oy), sprite.getchannel("A"))
    plate.alpha_composite(glow.filter(ImageFilter.GaussianBlur(40)))
    plate.alpha_composite(sprite, (ox, oy))

    # Glass reflection: the same curve as the shader's glassGloss().
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    e = ((x - 0.12) / 1.25) ** 2 + ((y + 0.95) / 1.42) ** 2
    gloss = np.clip((1 - e) * 40, 0, 1) * (0.35 + 0.65 * np.clip(1 - y / 0.5, 0, 1)) * 0.12
    shine = np.dstack([np.full((SIZE, SIZE), 255)] * 3 + [gloss * 255]).astype(np.uint8)
    plate.alpha_composite(Image.fromarray(shine, "RGBA"))

    # Hairline rim, then cut to the rounded square.
    ImageDraw.Draw(plate).rounded_rectangle((margin, margin, SIZE - margin, SIZE - margin), radius,
                                            outline=(255, 255, 255, 60), width=4)
    plate.putalpha(mask)
    out = Path(__file__).with_name("ghostcoat_icon.png")
    plate.save(out)
    print(out)


if __name__ == "__main__":
    main()
