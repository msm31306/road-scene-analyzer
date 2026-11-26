"""Write 3 synthetic road images and samples/boxes.csv for `python main.py demo --stub`.

PLACEHOLDERS ONLY: replace them with 3 real TuSimple test frames (and hand-drawn boxes) before
showing results. They exist so the one-command demo runs from a fresh clone without datasets.
Rendering reuses tests/fake_data.py (lanes consistent with configs/camera_tusimple.yaml).
One image also gets a perspective-warped demo reference sign (annotations/ref_signs/demo) so the
overlay shows a projected sign outline.

Usage (from the project root):
    .venv/bin/python tools/make_samples.py [--out samples] [--seed 0]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests import fake_data as fd  # noqa: E402  (after the path fix on purpose)

# Per image: (category, x, y, w, h) in original px. Placed on the road below the horizon.
VEHICLES = [
    [('car', 360, 430, 170, 100), ('bus', 820, 330, 200, 180)],
    [('car', 700, 450, 190, 112), ('motorcycle', 420, 470, 50, 83)],
    [('bus', 250, 300, 220, 200), ('car', 760, 470, 160, 94), ('motorcycle', 1060, 520, 56, 93)],
]
SIGN_REF = os.path.join(ROOT, 'annotations', 'ref_signs', 'demo', 'demo_exit_12.png')


def paste_sign(img, ref_path, quad):
    """Warp a reference panel onto img at quad (TL, TR, BR, BL image px)."""
    ref = cv2.imread(ref_path)
    if ref is None:
        return False
    h, w = ref.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(src, np.float32(quad))
    warped = cv2.warpPerspective(ref, H, (img.shape[1], img.shape[0]))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (img.shape[1], img.shape[0]))
    img[mask > 0] = warped[mask > 0]
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'samples'))
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for i, vehicles in enumerate(VEHICLES, start=1):
        xb, dashed = fd._frame_lanes(rng)
        img = fd._road_image(rng, xb, dashed, rng.uniform(0, fd.DASH_PERIOD), 320, n_shadows=i - 1)
        for cat, x, y, w, h in vehicles:
            fd._draw_vehicle(img, cat, x, y, w, h)
            rows.append({'image_id': f'road_0{i}', 'x': x, 'y': y, 'width': w, 'height': h})
        if i == 1 and paste_sign(img, SIGN_REF, [[1000, 60], [1240, 80], [1236, 250], [996, 236]]):
            print('pasted demo sign into road_01')
        cv2.imwrite(os.path.join(args.out, f'road_0{i}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'boxes.csv'), index=False)
    print(f'wrote {len(VEHICLES)} images and boxes.csv ({len(rows)} boxes) to {args.out}')


if __name__ == '__main__':
    main()
