# Reference signs and landmarks (sign matching, Experiment E4)

## Status: placeholders only

`demo/` holds 5 synthetic, procedurally drawn panels made by
`.venv/bin/python tools/make_demo_refs.py`. They exist only so `rsa/signs.py`, E4 and the
pipeline can be tested before the team has photos. **They must be replaced** before any
result is reported. Results on them are easier than reality: the scenes are synthetic
warps of the exact same pixels.

## What the team must collect

1. **5 to 10 reference photos** (one file per sign, put directly in this folder, `*.jpg` or `*.png`;
   the file name without extension becomes `ref_id`):
   - frontal (camera square to the sign), sign fills most of the frame, cropped to the sign face;
   - large and sharp, no motion blur; any resolution (references wider than `sign.max_ref_side`
     = 600 px are downscaled on load, and all homographies refer to the downscaled frame);
   - **textured**: text, logos, pictograms, map panels, shop fronts, campus landmarks.
     Avoid plain symmetric signs (stop, give way, plain arrows): SIFT finds few distinctive
     keypoints there and symmetric layouts produce ambiguous matches.
2. **About 25 real scene photos** that contain those signs at different angles and distances
   (some strongly oblique), put in `annotations/sign_scenes/`.
3. **Hand-clicked corners** for each sign in each scene photo, in `annotations/sign_corners.json`.

## `annotations/sign_corners.json` format

A JSON list, one entry per (scene image, reference) pair:

```json
[
  {"image": "sign_scenes/IMG_0412.jpg", "ref_id": "campus_gate",
   "corners": [[812.0, 301.5], [1104.0, 322.0], [1098.5, 540.0], [806.0, 515.0]]}
]
```

- `image`: path relative to `annotations/`.
- `ref_id`: file name of the reference without extension.
- `corners`: 4 points `[x, y]` in scene-image pixels (origin top-left), in the order
  **TL, TR, BR, BL of the sign face as it appears in the reference** (not the order on screen),
  i.e. the images of the reference corners `(0,0), (w-1,0), (w-1,h-1), (0,h-1)`.
  The reference photo must therefore be cropped exactly to the sign face.

Evaluate with `rows, false_pos = signs.run_real(refs, 'annotations/sign_corners.json', 'annotations', cfg, model)`.
Real-photo success rate = fraction of entries where `signs.match` returns `matched` and the
normalized corner error (mean corner error / diagonal of the clicked quad) is below
`sign.success_norm` (0.03). Normalizing makes the threshold independent of how large the
sign appears; failures (any status other than matched, unreadable images) count in the
denominator. `false_pos` lists references reported as matched in images where they are not
annotated, so every scene must have ALL visible references annotated. Reference corners are
in the stored (possibly downscaled) reference frame; scene corners are in original scene px,
which is the frame `match` works in.
