"""Render the homepage banner: particles drift around a box, then condense into a line of text.

Usage: python3 scripts/scatter_gif.py [--out images/scatter_v4.gif]
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT = "Welcome to a Sampler's Odyssey"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
SCALE = 2
W, H = 640 * SCALE, 160 * SCALE
N = 7000
FRAMES = 400
FLOW_END = 250   # frames of free drifting before condensing
SETTLE = 360     # frame by which particles have reached the text
DURATION_MS = 60
HOLD_MS = 2500   # how long the finished text stays before looping
MARGIN = 6 * SCALE

WHITE = (254, 254, 254)
BLUES = [(43, 77, 140), (53, 85, 145), (71, 101, 155), (112, 135, 177)]


def text_targets(rng):
    font_size = 10
    font = ImageFont.truetype(FONT, font_size)
    while font.getlength(TEXT) < 0.82 * W:
        font_size += 1
        font = ImageFont.truetype(FONT, font_size)
    mask = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(mask)
    left, top, right, bottom = draw.textbbox((0, 0), TEXT, font=font)
    draw.text(((W - (right - left)) / 2 - left, (H - (bottom - top)) / 2 - top), TEXT, fill=255, font=font)
    ys, xs = np.nonzero(np.asarray(mask) > 128)
    pick = rng.integers(0, len(xs), N)
    return np.stack([xs[pick], ys[pick]], axis=1).astype(float) + rng.uniform(-0.5, 0.5, (N, 2))


def reflect(x):
    lo = np.array([MARGIN, MARGIN], float)
    hi = np.array([W - 1 - MARGIN, H - 1 - MARGIN], float)
    x = np.where(x < lo, 2 * lo - x, x)
    x = np.where(x > hi, 2 * hi - x, x)
    return np.clip(x, lo, hi)


def attractor(t):
    """A slowly wandering well that sweeps the particle cloud around the box."""
    u = t / FLOW_END
    cx = W * (0.5 + 0.42 * np.sin(2 * np.pi * (0.9 * u + 0.1)))
    cy = H * (0.5 + 0.40 * np.sin(2 * np.pi * (1.7 * u)))
    return np.array([cx, cy])


def smoothstep(a, b, t):
    s = np.clip((t - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def render(x, shade):
    img = np.empty((H, W, 3), np.uint8)
    img[:] = WHITE
    xi = np.clip(np.round(x).astype(int), 0, [W - 2, H - 2])
    for dx in (0, 1):
        for dy in (0, 1):
            img[xi[:, 1] + dy, xi[:, 0] + dx] = shade
    return Image.fromarray(img)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="images/scatter_v4.gif")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    target = text_targets(rng)
    shade = np.array(BLUES, np.uint8)[rng.integers(0, len(BLUES), N)]
    x = np.stack([rng.uniform(MARGIN, W - MARGIN, N), rng.uniform(MARGIN, H - MARGIN, N)], axis=1)
    v = np.zeros_like(x)

    palette = Image.new("P", (1, 1))
    palette.putpalette(list(WHITE) + [c for b in BLUES for c in b] + [0] * (256 - 1 - len(BLUES)) * 3)

    frames = []
    for t in range(FRAMES):
        condense = smoothstep(FLOW_END, SETTLE, t)
        if condense < 1.0:
            c = attractor(min(t, FLOW_END))
            d = c - x
            swirl = np.stack([-d[:, 1], d[:, 0]], axis=1)
            flow = 0.002 * d + 0.002 * swirl
            v = 0.85 * v + (1 - condense) * flow + rng.normal(0, 1.8 * SCALE * (1 - condense), x.shape)
        else:
            v[:] = 0
        pull = condense * 0.18 * (target - x)
        x = reflect(x + (1 - condense) * v + pull)
        if t >= SETTLE:
            x = target.copy()
        frames.append(render(x, shade).quantize(palette=palette, dither=Image.Dither.NONE))

    durations = [DURATION_MS] * (FRAMES - 1) + [HOLD_MS]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


if __name__ == "__main__":
    main()
