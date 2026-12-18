"""Draw the project's cover image: an invented painting, a crop of it in hard shadow, and matching patches.

The painting is made from noise and curves. No artwork or photograph is used.
Run from the project folder: python src/cover_image.py  ->  results/figures/cover.png (1120 x 560)
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

W, H, S = 1120, 560, 2                      # final size, and how much larger to draw before shrinking
w, h = W * S, H * S
rng = np.random.default_rng(82)
INK, GOLD = (35, 26, 26), (235, 211, 160)      # dark outline and overlay; colour of the box and matching lines
yy, xx = np.mgrid[0:h, 0:w].astype(float)


def noise(sy, sx):
    n = gaussian_filter(rng.standard_normal((h, w)), (sy, sx), mode="wrap")
    return n / n.std()


def mix(a, b, t):
    return np.asarray(a, float) * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]


# Sky at dusk, with a sun
t = np.clip(yy / (0.62 * h) + 0.05 * noise(30, 160), 0, 1)
img = mix((38, 66, 92), (232, 150, 92), t ** 1.3)
sx, sy = 0.40 * w, 0.40 * h
r = np.hypot(xx - sx, yy - sy)
img = mix(img, (250, 208, 140), 0.7 * np.exp(-(r / (0.30 * h)) ** 2))
img[r < 0.085 * h] = (253, 236, 190)

# Layers of hills
for base, amp, waves, color in [(0.52, .050, (2.3, 5.1), (122, 104, 118)), (0.61, .060, (1.7, 4.3), (84, 98, 98)),
                                (0.72, .055, (2.1, 3.7), (46, 92, 80)), (0.84, .050, (1.3, 4.9), (26, 62, 54))]:
    p = rng.uniform(0, 6.28, 2)
    line = h * (base + amp * np.sin(waves[0] * 6.28 * xx / w + p[0]) + amp * .45 * np.sin(waves[1] * 6.28 * xx / w + p[1]))
    inside = yy > line
    shade = 1 + 0.22 * np.exp(-(yy - line) / (0.05 * h))
    img = np.where(inside[..., None], np.array(color) * shade[..., None], img)

# Trees and a small house, placed where the crop is taken from
pic = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(pic)
def tree(x, y, size, color):
    d.rectangle([x - size * .05, y - size * .3, x + size * .05, y], fill=(52, 36, 30))
    for k in range(3):
        top, half = y - size * (1 - .24 * k), size * (.17 + .07 * k)
        d.polygon([(x, top), (x - half, top + size * .42), (x + half, top + size * .42)], fill=color)
for x, y, s, c in [(.305, .80, 190, (28, 74, 60)), (.335, .83, 230, (20, 58, 50)), (.455, .81, 170, (30, 78, 62)),
                   (.12, .88, 260, (16, 46, 42)), (.17, .91, 200, (20, 54, 48)), (.88, .90, 260, (16, 46, 42)), (.94, .88, 200, (20, 54, 48))]:
    tree(x * w, y * h, s, c)
hx, hy = .375 * w, .80 * h
d.rectangle([hx, hy - 96, hx + 120, hy], fill=(226, 196, 160)); d.polygon([(hx - 18, hy - 92), (hx + 60, hy - 164), (hx + 138, hy - 92)], fill=(176, 72, 48))
d.rectangle([hx + 46, hy - 56, hx + 76, hy], fill=(84, 50, 40)); d.rectangle([hx + 12, hy - 70, hx + 34, hy - 46], fill=(252, 220, 140)); d.rectangle([hx + 88, hy - 70, hx + 110, hy - 46], fill=(252, 220, 140))

# Brush texture: nudge pixels along a smooth field, then add fine strokes
a = np.asarray(pic, float); dx, dy = 3.5 * noise(9, 26), 2.5 * noise(9, 26)
a = np.stack([map_coordinates(a[..., c], [yy + dy, xx + dx], order=1, mode="nearest") for c in range(3)], -1)
a = np.clip(a * (1 + 0.045 * noise(1.5, 14) + 0.03 * noise(3, 3))[..., None], 0, 255)
paint = Image.fromarray(a.astype(np.uint8))

# The crop, then the same crop enlarged and in hard shadow
cx, cy, side = int(.292 * w), int(.545 * h), 336
crop = paint.crop((cx, cy, cx + side, cy + side)).resize((520, 520), Image.LANCZOS)
c = np.asarray(crop, float); v, u = np.mgrid[0:520, 0:520]
shadow = gaussian_filter((v > 120 + .75 * u).astype(float), 2)
c = np.clip(c * (1.16 - .66 * shadow)[..., None], 0, 255)
crop = Image.fromarray(c.astype(np.uint8))

# Put it together: dim the painting slightly, then the grid, the box, the card and the matches
out = Image.blend(paint, Image.new("RGB", (w, h), INK), .16).convert("RGBA")
keep = paint.crop((cx, cy, cx + side, cy + side)); out.paste(keep, (cx, cy))
lay = Image.new("RGBA", (w, h)); d = ImageDraw.Draw(lay)
for k in range(1, 28):
    d.line([(k * w / 28, 0), (k * w / 28, h)], fill=(255, 255, 255, 26), width=2)
for k in range(1, 14):
    d.line([(0, k * h / 14), (w, k * h / 14)], fill=(255, 255, 255, 26), width=2)
out = Image.alpha_composite(out, lay)
X, Y = int(.515 * w), int(.27 * h)
sh = Image.new("RGBA", (w, h)); ImageDraw.Draw(sh).rectangle([X - 4, Y + 10, X + 548, Y + 560], fill=(0, 0, 0, 150))
out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(22)))
d = ImageDraw.Draw(out); d.rectangle([X - 12, Y - 12, X + 532, Y + 532], fill="white"); out.paste(crop, (X, Y))
d.rectangle([cx - 4, cy - 4, cx + side + 4, cy + side + 4], outline=GOLD, width=9)
lay = Image.new("RGBA", (w, h)); d = ImageDraw.Draw(lay)
for fx, fy in [(.62, .13), (.86, .46), (.40, .90)]:
    p, q = (cx + fx * side, cy + fy * side), (X + fx * 520, Y + fy * 520)
    d.line([p, q], fill=GOLD + (235,), width=6)
    for m, R in ((p, 11), (q, 15)):
        d.ellipse([m[0] - R, m[1] - R, m[0] + R, m[1] + R], fill=GOLD, outline=INK, width=4)
out = Image.alpha_composite(out, lay).convert("RGB").resize((W, H), Image.LANCZOS)
out.save("results/figures/cover.png")
print("saved", out.size)
