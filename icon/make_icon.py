"""Draw the GhostCoat app icon: a bedsheet ghost wearing a coat, as pixel art
on the app's blue gradient, shaped and shadowed to the macOS icon template. Writes ghostcoat_icon.png
(1024 px) next to this script.  Run: .venv/bin/python icon/make_icon.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter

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


def squircle(size, box, corner=250, n=3.0, ss=4):
    """Anti-aliased alpha mask of a macOS-style rounded square filling `box` =
    (x0, y0, x1, y1): straight sides with continuous (superellipse) corners
    that start `corner` px from each edge, approximating Apple's icon shape."""
    x0, y0, x1, y1 = box
    c = (np.arange(size * ss) + 0.5) / ss
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    dx = np.clip(np.abs(c - (x0 + x1) / 2) - (hx - corner), 0, None) / corner
    dy = np.clip(np.abs(c - (y0 + y1) / 2) - (hy - corner), 0, None) / corner
    inside = (dx[None, :] ** n + dy[:, None] ** n) <= 1
    return Image.fromarray((inside * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def main():
    rows = [r for r in GHOST.strip().splitlines()]
    gh, gw = len(rows), len(rows[0])
    assert all(len(r) == gw for r in rows), "ragged pixel map"

    # macOS icon grid: 824 px body centred on the 1024 canvas, continuous corners.
    margin = 100
    box = (margin, margin, SIZE - margin, SIZE - margin)
    mask = squircle(SIZE, box)

    # Body: the app's vertical gradient, lit from above like Sequoia icons.
    t = np.linspace(0, 1, SIZE)[:, None, None]
    grad = np.array(TOP) + (np.array(BOTTOM) - np.array(TOP)) * t
    plate = Image.fromarray(np.broadcast_to(grad, (SIZE, SIZE, 3)).astype(np.uint8)).convert("RGBA")
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    light = np.clip(1 - ((x - 0.5) / 0.55) ** 2 - ((y - 0.05) / 0.5) ** 2, 0, 1) ** 1.5 * 0.22
    plate.alpha_composite(Image.fromarray(
        np.dstack([np.full((SIZE, SIZE), 255)] * 3 + [light * 255]).astype(np.uint8), "RGBA"))

    # Ghost: one pixel-art cell = `cell` px, crisp edges, inset with room to breathe.
    cell = 24
    sprite = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    for yy, row in enumerate(rows):
        for xx, ch in enumerate(row):
            if ch in COLORS:
                sprite.putpixel((xx, yy), COLORS[ch] + (255,))
    sprite = sprite.resize((gw * cell, gh * cell), Image.NEAREST)
    ox, oy = (SIZE - sprite.width) // 2, (SIZE - sprite.height) // 2 + 8
    alpha = sprite.getchannel("A")
    glow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    glow.paste((150, 190, 255, 90), (ox, oy), alpha)
    plate.alpha_composite(glow.filter(ImageFilter.GaussianBlur(36)))
    shadow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    shadow.paste((0, 8, 40, 110), (ox, oy + 14), alpha)
    plate.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(14)))
    plate.alpha_composite(sprite, (ox, oy))

    # Hairline inner rim: brighter on top, fading down, as on system icons.
    rim = ImageChops.subtract(mask, squircle(SIZE, (margin + 3, margin + 3, SIZE - margin - 3,
                                                    SIZE - margin - 3)))
    fade = Image.fromarray((np.clip(1 - y * 1.4, 0.15, 1) * 90).astype(np.uint8))
    rim_layer = Image.new("RGBA", (SIZE, SIZE), (255, 255, 255, 0))
    rim_layer.putalpha(ImageChops.multiply(rim, fade))
    plate.alpha_composite(rim_layer)
    plate.putalpha(mask)

    # Drop shadow under the body, per Apple's macOS icon template.
    out_img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    sh = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    sh.paste((0, 0, 0, 77), (0, 12), mask)
    out_img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14)))
    out_img.alpha_composite(plate)

    out = Path(__file__).with_name("ghostcoat_icon.png")
    out_img.save(out)
    print(out)


if __name__ == "__main__":
    main()
