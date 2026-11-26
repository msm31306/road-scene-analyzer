"""Generate 5 synthetic, textured placeholder reference signs for rsa/signs.py.

PLACEHOLDERS ONLY: the team must replace them with real phone photos (see
annotations/ref_signs/README.md). They exist so matching, E4 and the pipeline can be
tested before the photos are taken.

Usage (from the project root):
    .venv/bin/python tools/make_demo_refs.py [--out annotations/ref_signs/demo] [--seed 0]

Each panel gets a different base colour, a smooth random texture, text drawn with
cv2.putText, and shapes. Texture and text matter: SIFT needs many distinct corners and
blobs, and a plain red octagon would give too few keypoints (the same reason real
references must be textured signs).
"""
import argparse
import os

import cv2
import numpy as np

PANELS = [
    ('demo_exit_12', (60, 120, 20), ['EXIT 12', 'CAIRO 45 km', 'GIZA 18 km'], (480, 320)),
    ('demo_speed_80', (255, 255, 255), ['SPEED', 'LIMIT', '80'], (300, 400)),
    ('demo_detour', (0, 140, 255), ['DETOUR', '<< RIGHT LANE', 'WORKS 2 km'], (460, 300)),
    ('demo_parking', (150, 60, 10), ['P', 'PARKING', 'MAX 2h 8-20'], (340, 420)),
    ('demo_campus', (40, 40, 160), ['CAMPUS', 'GATE 3', 'ENG. BLDG B'], (500, 340)),
]


def smooth_texture(rng, h, w, scale=24, amp=28):
    """Low-pass random field: upsampled noise gives blob-like texture SIFT can lock onto."""
    small = rng.normal(0, 1, (h // scale + 2, w // scale + 2, 3)).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return field * amp


def make_panel(rng, base_bgr, lines, wh):
    """Draw one sign-like panel (BGR uint8, size wh) with border, text, shapes and texture."""
    w, h = wh
    img = np.full((h, w, 3), base_bgr, np.float32) + smooth_texture(rng, h, w)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ink = (0, 0, 0) if np.mean(base_bgr) > 128 else (255, 255, 255)
    cv2.rectangle(img, (6, 6), (w - 7, h - 7), ink, 6)
    # asymmetric shapes, so the matcher cannot confuse a rotated view with the true one
    for _ in range(int(rng.integers(4, 8))):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        kind = rng.integers(3)
        x, y = int(rng.integers(20, w - 40)), int(rng.integers(20, h - 40))
        r = int(rng.integers(8, 28))
        if kind == 0:
            cv2.circle(img, (x, y), r, c, -1)
        elif kind == 1:
            cv2.rectangle(img, (x, y), (x + r * 2, y + r), c, -1)
        else:
            pts = np.array([[x, y], [x + 2 * r, y + r // 2], [x + r // 2, y + 2 * r]], np.int32)
            cv2.fillPoly(img, [pts], c)
    n = len(lines)
    for i, text in enumerate(lines):
        font_scale = 1.6 if len(text) <= 6 else 1.0
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, font_scale, 2)
        y = int(h * (i + 1) / (n + 1) + th / 2)
        cv2.putText(img, text, (max(12, (w - tw) // 2), y), cv2.FONT_HERSHEY_DUPLEX,
                    font_scale, ink, 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default='annotations/ref_signs/demo')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for name, base, lines, wh in PANELS:
        path = os.path.join(args.out, name + '.png')
        cv2.imwrite(path, make_panel(rng, base, lines, wh))
        print('wrote', path)


if __name__ == '__main__':
    main()
