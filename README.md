# Road Scene Analyzer (CSE 353 final project)

Lane estimation (classical candidates + RANSAC in a bird's-eye view, optionally filtered by a
lane-patch CNN), object classification of supplied boxes (small CNN), and SIFT reference-sign
matching, all driven by one YAML file per experiment.

Design: `docs/architecture.md`. Module contracts: `docs/contracts.md`. AI usage: `AI_USAGE.md`.

Steps marked **[needs data]** only work after the datasets are downloaded (section 2).

## 1. Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q          # unit tests, no datasets needed
```

Run every command from the project root with `.venv/bin/python` (or activate the venv).
On Apple Silicon set `export PYTORCH_ENABLE_MPS_FALLBACK=1` before training.

## 2. Data (download once, not committed)

| Dataset | Put it in | What is needed |
|---|---|---|
| TuSimple lane detection | `data/tusimple/` | `clips/`, `label_data_0313.json`, `label_data_0531.json`, `label_data_0601.json`, `test_label.json` (test clips under the same root) |
| BDD100K | `data/bdd100k/` | 100K images in `images/100k/{train,val}` and detection labels `labels/det_20/det_train.json`, `det_val.json` |
| CULane (optional) | `data/culane/` | test part only, plus the test category lists (night, shadow, ...) for difficulty tags |
| Own reference signs | `annotations/ref_signs/` | 5 to 10 frontal photos of textured signs (jpg/png) |
| Own TuSimple boxes | `annotations/tusimple_boxes.csv` | `image_id,x,y,width,height,label` on about 50 TuSimple test images |

Check each dataset license allows academic course use before downloading.
Paths are set in the `paths:` block of each config.

## 3. Prepare splits and caches **[needs data]**

```bash
python main.py prep                     # both datasets; --which tusimple | bdd for one
```

Writes fixed split lists to `splits/` (grouped by clip / video, seed 0, committed) and
`cache/lane_patches_{train,val,test}.npz`, `cache/object_crops_{train,val,test}.npz`.
Splits are made before any cropping, so no source image appears in two splits.

The road homography uses 4 points picked once per camera. To re-pick them on a real frame:

```bash
python main.py pick-points data/tusimple/clips/0313-1/6040/20.jpg --out configs/camera_tusimple.yaml
```

Click top-left, top-right, bottom-right, bottom-left road points (needs a GUI matplotlib backend).

## 4. Train **[needs data]**

```bash
python main.py train configs/E1.yaml --model lane_cnn --seed 0       # -> runs/lane_cnn_s0/
python main.py train configs/E2.yaml --model object_cnn --seed 0     # -> runs/object_cnn_aug_s0/
python main.py train configs/E2.yaml --model dense --seed 0          # -> runs/dense_aug_s0/
```

Each run folder holds `best.pt` (best validation macro-F1), `curves.csv`, `curves.png`,
`config.yaml` and `meta.json` (seed, git commit, hardware, class counts). An existing run with
the same settings is reused; one with different settings stops with an error instead of being
silently reused.

## 5. Predict on your own images

```bash
python main.py predict --config configs/demo.yaml \
    --images path/to/images_or_folder --boxes boxes.csv --out runs/predict_x \
    [--lane-weights runs/lane_cnn_s0/best.pt] [--object-weights runs/object_cnn_noaug_s0/best.pt] \
    [--refs annotations/ref_signs] [--stub]
```

`boxes.csv` has columns `image_id,x,y,width,height` (original image px, origin top-left).
`image_id` may be the file name, the file stem, or the path relative to the `--images` folder.
Without weights, `--stub` uses the dummy seams (all-ones patch scorer, constant `car` classifier),
so the pipeline runs end to end before any model is trained.

## 6. One-command end-to-end example

```bash
python main.py demo            # trained weights from runs/ (see section 5)
python main.py demo --stub     # dummy seams: works without any trained weights
```

Runs `predict` with `configs/demo.yaml` on the images in `samples/` with `samples/boxes.csv`,
writing to `runs/demo/`. `--stub` forces the dummy seams (all-ones patch scorer, constant `car`
classifier). Sign references for the demo come from `annotations/ref_signs/demo`.

The 3 sample images are real TuSimple test frames with boxes drawn by eye (see `samples/README.md`).
On a machine without the dataset, `python tools/make_samples.py` writes synthetic placeholders instead.

## 7. Validation tuning and preprocessing comparison **[needs data]**

The test split is used once. Thresholds are chosen on the TuSimple validation split first:

```bash
python main.py exp-preproc configs/E1.yaml   # gray/hsv x gaussian/bilateral -> runs/E1_preproc/metrics.md
python main.py tune configs/E1.yaml          # -> runs/E1/tuned.yaml, prints lines to paste into configs
```

* `exp-preproc`: candidate pixel precision and recall in the top view against the warped label
  (pooled over images; `recall_marking` ignores dash-gap label pixels) plus classical lane MAE and
  valid fraction. Copy the chosen `lane.color` / `lane.filter` into the configs.
* `tune`: step 1 grid over `lane.fit.residual_threshold` x `lane.fit.min_inliers` on the classical
  arm (shared by both E1 arms); step 2 grid over `lane.patch.threshold` for the CNN arm.
  Rule: lowest `mae_valid` among settings whose valid fraction is within 0.02 of the best valid
  fraction (so a strict setting cannot win by giving up on hard images); ties keep the earlier
  (default) grid entry. Paste the printed values into every config.
* `exp configs/E1.yaml` refuses to run on test when `runs/E1/tuned.yaml` is missing or the config
  differs from it; `--allow-untuned` overrides this and marks the result `UNTUNED`.

## 8. Experiments **[needs data]**

```bash
python main.py exp configs/E1.yaml   # classical vs CNN-filtered lane candidates (lane.patch_filter)
python main.py exp configs/E2.yaml   # dense MLP vs object CNN (train.object.model), 3 seeds
python main.py exp configs/E3.yaml   # object CNN without vs with affine augmentation, 3 seeds
python main.py exp configs/E4.yaml   # affine vs homography sign matching, mild vs strong warps
```

Further experiments (same command, one config each; results in `docs/results_summary.md`):

```bash
python main.py exp configs/E1b.yaml  # curved lanes and Kalman smoothing over the clip (final lane method)
python main.py exp configs/E1c.yaml  # lane-change tracker options (negative result)
python main.py exp configs/E5.yaml   # val-tuned logit bias for motorcycle and bus
python main.py exp configs/E6.yaml   # temperature scaling (calibration)
python main.py exp configs/E7.yaml   # lane-departure warning
python main.py exp configs/E8.yaml   # distance from the ground-plane homography
python main.py exp configs/E9.yaml   # Grad-CAM checks
python main.py exp configs/E10.yaml  # optical flow (synthetic ground truth, real clips, labeled points)
python main.py exp configs/E11.yaml  # own phone videos (needs annotations/own_lanes)
python main.py exp configs/E12.yaml  # Hough vs RANSAC line fitting (optional comparison)
```

Each config is one complete file. The single changed factor is listed under `arms:`; all other
keys are identical between arms. Each experiment trains what is missing, evaluates on the fixed
test split, and writes `runs/<E>/metrics.json` and `runs/<E>/metrics.md`:

* E1: lane MAE (px at the 8 eval rows) and valid fraction per arm, paired per-image difference
  with 95% BCa bootstrap CI, per-tag table, share of false candidate pixels removed by the filter,
  runtime per stage. Per-image rows in `runs/E1/per_image.csv`.
* E2, E3: accuracy, macro-F1, per-class F1 as mean +- std over seeds 0, 1, 2; confusion matrices;
  learning curves in each run folder; a domain-transfer row on `annotations/tusimple_boxes.csv`
  (skipped, and said so, while that file does not exist).
* E4: synthetic warps with exact ground truth: success (matched and corner error / true sign
  diagonal < `sign.success_norm`), success at several normalized thresholds, corner error, inliers
  per model and strength, paired homography minus affine differences with CI
  (`runs/E4/trials.csv`). With `annotations/sign_corners.json` (format in
  `annotations/ref_signs/README.md`) also the real-photo success rate, normalized corner error and
  false positives per model (`runs/E4/real_trials.csv`).

Scoring predictions against hand-labeled boxes (domain transfer row):

```bash
python main.py evaluate --pred runs/predict_x/predictions.csv --gt annotations/tusimple_boxes.csv
```

Failed or unclassified boxes count as wrong; nothing is dropped.

## 9. Output files (per image, in the `--out` folder)

TuSimple ids contain slashes (`clips/0313-1/6040/20.jpg`); file names replace them with `_`
and drop the extension (`clips_0313-1_6040_20_overlay.png`).

| File | Content |
|---|---|
| `{id}_overlay.png` | original image with fitted lane boundaries (green), each supplied box with its predicted class and score beside it, the projected outline of every matched sign (magenta), and a red status line when lanes are `insufficient_evidence` or failed |
| `{id}_topview.png` | rectified road (bird's-eye view, arbitrary scale) with candidate pixels tinted red and fitted lane lines in green |
| `{id}_geometry.json` | `H_road` (direction `image_px -> topview_px`), `H_inv`, camera src/dst points and top-view size, lane parameters (`x = a*y + b in topview px`), lane status, lane x at the eval rows in original px, sign results (`H_ref_to_img`, direction `reference_px -> image_px`, projected corners, inliers, status), per-path status and errors, per-stage timings in ms, image resolution |
| `predictions.csv` | one row per input box, input order and values preserved: `image_id,x,y,width,height,predicted_class,score,status` |
| `summary.csv` | per image lane status, box counts, errors and stage timings |

Box `status`: `processed` (classified), `not_classified` (no classifier loaded), `failed` (box
degenerate or fully outside the image, image unreadable, or the classifier raised). Failed rows
are kept with an empty `predicted_class`. Ground-truth labels are never written to outputs.

## 10. Coordinate conventions

* Original image pixels, origin top-left, x right, y down: boxes, overlays, lane metric, sign corners.
* Top-view pixels: lane fitting and patches. The scale is arbitrary (no physical measurements),
  so lane parameters are not in meters.
* Reference-sign pixels: SIFT reference images only.
* Every homography name states its direction: `H_road` image to top view, `H_inv` top view to
  image, `H_ref_to_img` reference to scene image. All 3x3 float64.
* Lanes are modeled as `x = a*y + b` in the top view because lanes are near-vertical there.

## 11. Reproducibility

* Seeds are set for `random`, `numpy` and `torch` (`rsa.train.set_seed`) and recorded in every run.
* Split files in `splits/` are fixed and committed; the test split is used once per final run.
* Thresholds are tuned on validation only (`main.py tune`, `runs/E1/tuned.yaml`) and written back
  into `configs/`; E1 checks that the config matches before touching the test split.
* MPS kernels are not bit-exact, so classifier comparisons report mean +- std over 3 seeds.
* Every number in a report table comes from `runs/<E>/metrics.json`, produced by one config.
* `requirements.txt` lists the packages; regenerate pinned versions with `pip freeze`.

## 12. Tests

```bash
python -m pytest tests -q
```

`tests/test_pipeline.py` uses stub modules injected through `sys.modules`, so the pipeline
tests run without datasets or trained weights.

## 13. AI usage

See `AI_USAGE.md` for the log of AI assistance (tool, file or function, help given, and what the
team checked or changed). It is the source for the report's AI Usage Statement.

## 14. GUI (any road photo)

```bash
.venv/bin/pip install -r requirements-gui.txt   # gradio, pinned
.venv/bin/python app.py                          # http://127.0.0.1:7860, opens the browser; --no-browser for headless
```

* Drop a photo (or click an example): **Analyze runs by itself on upload**, no clicks needed. The result
  overlay, bird's-eye view, box table, sign matches, timings and downloads (geometry JSON, predictions CSV) are
  rendered by `rsa.pipeline.run` + `rsa.pipeline.export`, the same code as `main.py predict`.
* **Gap to the vehicle ahead** (optional, "Gap to car ahead" checkbox in both tabs, off by default; `rsa.distance.lead_gaps`, calibrated camera only): each vehicle within 50 m gets
  `gap N m`, the bumper-to-bumper distance to the next vehicle ahead in the same lane (lane = lateral position / 3.7 m,
  assumed class lengths `distance.class_length_m`), in the box label and the `gap_to_vehicle_ahead` column; the status
  line names the nearest vehicle in your lane. Not evaluated (no ground-truth gaps): a display feature.
* **Video tab sample clips**: `samples/video_traffic.mp4`, `video_lane_change.mp4`, `video_highway.mp4` (10 TuSimple
  test clips each, chosen by rule; make them with `.venv/bin/python tools/make_sample_videos.py`, gitignored).
  Click one to process it.
* Input normalization: EXIF orientation is applied (`PIL.ImageOps.exif_transpose`), then the photo is scaled to
  cover 1280x720 and center-cropped to 16:9 (optional: pad). Crop is the default because black pad bars are strong
  straight edges that would mislead the edge detector and the vanishing point estimate.
* **Boxes** radio (`rsa/proposals.py`). In every mode the class shown and exported is OUR object CNN's
  (`rsa.models.make_crop_classifier` on `rsa.data.letterbox_crop` crops); automatic box detection is optional in the brief.
  * *Auto (detector)*, default: a pretrained COCO detector (torchvision `fasterrcnn_resnet50_fpn_v2`, weights
    `DEFAULT`) is used ONLY as a region proposer: car / bus / motorcycle / truck detections with score >= 0.4,
    short side >= 16 px, class-agnostic NMS 0.6. The table shows the detector class as `proposal_label` next to our
    CNN's `predicted_class` and `score`. The detector is loaded once (lazily) and its proposals are cached per image,
    so toggles do not rerun it. About 3.5 to 4 s per image on the M3 CPU (with training running), 2 s model load once.
  * *Auto (sliding window)*: our CNN only. Square windows of 48 / 80 / 128 / 192 px at half-window stride, only
    where the window bottom is below the horizon (vanishing point row of the camera trapezoid), batch-classified;
    non-background with score > 0.9 is kept, NMS 0.3. About 1 to 3 s per image; noisier (it is a crop classifier,
    not a detector): expect boxes on road texture and signs, and misses on far cars.
  * *Manual (click)*: click two opposite corners on the preview, or edit the table (normalized 1280x720 px). Clicking
    a box switches the radio to Manual. Auto boxes are copied into the editable table, so they can be fixed and reused.
  * Boxes our CNN calls background are listed with status `rejected: background`; **Hide background boxes** hides
    them in the overlay (off: drawn thin and gray). The CSV keeps every box.
* Lanes on arbitrary photos: the slider trapezoid (TuSimple camera by default) is tried first; if it does not give
  both boundaries, the Auto-estimate vanishing point camera is tried once and used only if it gives both. The status
  says which camera was used; if both fail it reports insufficient evidence.
* Signs are automatic (SIFT against every reference over the whole image); the status lists the searched references,
  since only those can match.
* **Advanced: road geometry**: the road trapezoid is set by vanishing point (x, y), top row, bottom row, bottom
  center and bottom width; its sides always pass through the vanishing point so straight lanes stay parallel in the
  top view (the top width is derived, not free). Defaults reproduce `configs/camera_tusimple.yaml` exactly.
  **Auto-estimate** uses Canny + HoughLinesP in the lower half, keeps 15 to 75 degree segments split into left/right
  leaning sets, intersects all left/right pairs and takes the length-weighted consensus cluster; on failure the
  sliders stay unchanged and a message says so. **Save camera YAML** writes `configs/camera_custom.yaml`.
* Toggles: Lanes, Objects, Signs, CNN filter (E1 classical vs CNN-filtered candidates on your own photo).
  **Show pipeline stages** adds the candidate mask, top-view mask before/after the patch filter and the patch score map
  (ticking it after Analyze fills the panels at once, using the camera that Analyze used).
* Timings tab: pipeline stages plus `gui.camera_check`, `gui.camera_auto_vp`, `gui.proposals.*`, `gui.stages`, `gui.total`.
* Missing weights fall back to the dummy seams with a visible note. Inference defaults to CPU.
* Limits: the CNNs were trained on TuSimple / BDD100K and may not transfer to local roads; a different camera
  height or pitch changes the right trapezoid, so align it per camera setup.

Code: `app.py` (UI, handler tests in `tests/test_gui_app.py`), `rsa/gui_helpers.py` (pure, tested in `tests/test_gui_helpers.py`),
`rsa/proposals.py` (tested in `tests/test_proposals.py`). Screenshots: `docs/gui_screenshot.png`, `docs/gui_auto_screenshot.png` (zero-click result on a 21:9 photo).
