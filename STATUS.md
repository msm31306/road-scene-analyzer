# Status (updated by Claude at each milestone)

Last update: 2026-11-29. Phases 1 to 3 done; E10 optical flow, E1c lane-change tracker (negative result, E1b stays final), challenge and difficulty breakdown, preprocessing comparison done. Report drafted (Claude Doc), slides built locally (`tools/make_slides.py`, deck and dataset-frame figures not in git). E11 own-data tooling ready, waiting for footage.

## Results
- Summary for the report: `docs/results_summary.md` (all tables, data counts, limitations).
- Visual examples: `docs/examples/` (8 panels, rule-based selection, 3 failures/invalid).
- E1: `runs/E1/metrics.md` (final, calibrated lane prior) and `runs/E1_ablation_nearest_center/metrics.md`.
- Phase 1 and 2: `runs/E1b` (curved lanes + temporal smoothing), `runs/E5` (class bias), `runs/E6` (calibration), `runs/significance.md`.
- E2, E3, E4: `runs/E2|E3|E4/metrics.md`. Learning curves: `runs/<run>/curves.png`.
- Phase 3: `runs/E7` (lane departure), `runs/E8` (distance), `runs/E9` (Grad-CAM).
- Later: `runs/E10` (optical flow), `runs/E1c` (lane-change tracker, `vs_E1b.md`), `runs/E1_preproc` (gray/HSV x filters), `runs/challenges` (easy/moderate/difficult), `runs/run_details.md`, `runs/E12` (Hough vs RANSAC).

## Use it
```bash
cd "/Users/macstoreeg/cv final project "
.venv/bin/python app.py                 # GUI, fully automatic on upload (Image and Video tabs)
.venv/bin/python -m pytest tests -q     # 272 tests
.venv/bin/python main.py exp configs/E1.yaml
```
- Image tab: drop a photo. The box table has a distance column: metres only for a 1280x720 dash-cam frame
  with the default (TuSimple) trapezoid, otherwise "n/a (uncalibrated camera)". Click a table row (or use the
  Explain tab dropdown) to see the Grad-CAM of our CNN for that box.
- Video tab: drop an mp4 / mov. Output: annotated H.264 video (lanes, tracked vehicles with id, class and
  calibrated probability, lane-departure banner, per-frame untracked signs every 10 frames), tracks and frames
  CSV, summary with ms per frame and the camera used. About 110 ms per frame; default cap 300 frames.
  Portrait clips: pick a rotation if the clip plays sideways; non-16:9 frames are letterboxed by default.

## Still owned by the team
- Write the report and slides (the brief forbids an LLM producing the whole project); fill the TODO column in `AI_USAGE.md`.
- Label the remaining 9 optical-flow clips (`tools/label_points.py`), then rerun E10.
- Film own drives and label 30+ frames (`tools/own_data.py`, `tools/label_lanes.py`), then run E11.
- Fill the contributions sections in the report and slides.
- Optionally replace substitutes: own sign photos.
