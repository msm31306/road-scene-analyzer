# Own-camera lane labels (E11)

This folder holds our own manual lane labels for E11, a held-out lane test on phone videos of local roads.
Nothing here is used for training or tuning. Every lane setting comes from `configs/E1b.yaml`, which was tuned on TuSimple validation.

Files written here by the tools:
- `selection.json`: the frames to label. They are chosen by a fixed rule (`tools/own_data.py select`), never by eye.
- `<session>.json`: our clicks for one capture session (`tools/label_lanes.py`). The format is described at the top of `rsa/own.py`.

Frames and videos go under `data/own/`, which is gitignored (faces and number plates). Camera files are saved as `configs/camera_own_<session>.yaml` and are committed.

## 1. Filming

- Hold the phone in landscape and mount it rigidly on the windshield or dashboard, centred behind the mirror if possible. Do not touch the phone during a drive. The camera must stay fixed, because each session gets one road camera.
- Point the camera straight ahead, level, with the horizon at about 30 to 40% from the top of the frame. A little hood at the bottom is fine.
- Shoot at 1080p or 720p in 16:9 at 30 fps. Turn off stabilization modes that crop or warp, if the phone allows it.
- Record 2 or 3 drives of 1 to 3 minutes each, on different roads, all with painted lane lines. Do daytime drives, plus one at dusk or night if you can. Shadows, faded paint and curves are welcome, because each frame gets a challenge tag.
- One drive is one session. Keep each drive in its own file and give it a short name such as `cairo_ring`, `nasr_day` or `zayed_night` (letters, digits, `_`, `-`).
- Only the driver's view of public roads. Do not film people up close.

## 2. Commands, in order (from the project root)

Copy the videos to `data/own/videos/` first.

```bash
# 1) frames: 1 frame every 2 s (from 2 s), near-duplicates skipped, normalized to 1280x720 like the GUI
.venv/bin/python tools/own_data.py extract data/own/videos/cairo_ring.mp4 --session cairo_ring
.venv/bin/python tools/own_data.py extract data/own/videos/nasr_day.mp4  --session nasr_day
.venv/bin/python tools/own_data.py extract data/own/videos/zayed_night.mp4 --session zayed_night
#    (if a video plays sideways: add --rotate 90, or 270)

# 2) choose the frames to label (fixed rule: 15 per session, evenly spaced, at least 30 in total),
#    once, after ALL sessions are extracted. Also saves 19 frames before each chosen frame for the temporal arms.
.venv/bin/python tools/own_data.py select

# 3) one road camera per session. Manual (preferred, and reported as manual point selection):
.venv/bin/python tools/own_data.py camera --session cairo_ring --method manual
.venv/bin/python tools/own_data.py camera --session nasr_day --method manual
.venv/bin/python tools/own_data.py camera --session zayed_night --method manual
#    Fallback, automatic vanishing point (as the GUI's Auto-estimate):
#    .venv/bin/python tools/own_data.py camera --session zayed_night --method auto

# 4) label (resumes where you stopped; one person per session, write your name)
.venv/bin/python tools/label_lanes.py --session cairo_ring --annotator mohamed
.venv/bin/python tools/label_lanes.py --session nasr_day --annotator hana
.venv/bin/python tools/label_lanes.py --session zayed_night --annotator mohamed
.venv/bin/python tools/own_data.py status          # frames, selected, labeled, camera per session

# 5) the experiment (after the main.py dispatch for E11 is added)
.venv/bin/python main.py exp configs/E11.yaml       # -> runs/E11/metrics.md, per_image.csv, examples/
```

Until labels exist, step 5 prints `pending: no labels yet` and writes nothing.

### Clicking the camera points (step 3)

A matplotlib window opens on the middle selected frame of the session. Click the centre of the paint of your own lane's two lines, in this order:
1. left line, far: as high up as the line is still clear;
2. right line, far: at about the same height;
3. right line, near: at the bottom of the road;
4. left line, near: at about the same height.

Use a straight stretch. Between dashes, click where the line would run. If that frame is in a curve or the lines are hidden, rerun with `--frame <name>` and choose another frame of the session from `data/own/<session>/`. The tool then builds the camera with the same rule as `configs/camera_tusimple.yaml`, so the TuSimple lane prior still applies. Your clicks are saved in the camera file.

## 3. Labeling rules (step 4)

The window shows the frame with 8 horizontal guide rows (y = 430 to 710, the rows E1 scores). The highlighted row and the word LEFT or RIGHT next to the cursor tell you what to click.

- **What to click: the centre of the painted line** (its middle, not its inner edge). This is the TuSimple convention, which our metric was built on.
- **Which lines:** the two lines of the lane the car is in. At the bottom of the image, the left line is the nearest line left of the image centre and the right line is the nearest line right of it. This is how the TuSimple ground truth picks its ego lines.
- **Dashed lines:** TuSimple labels run through the gaps, so do the same. On a row that falls between two dashes, click where the line runs, following the line through the dashes.
- **Skip a row (`x`)** only when the line really cannot be seen there: a vehicle covers it, the paint is completely gone, or the line leaves the image. Skip the rest of a side with `n`, for example when the line ends.
- **Road edge without paint:** do not click the kerb or the asphalt edge. Skip it, because the pipeline only looks for paint.
- **Lane change in progress** (the car is on a line): apply the same image-centre rule at the bottom row. Do not guess where the car is going.
- **Tag every frame** with the main difficulty: `1` easy, `2` shadow, `3` night (dusk or dark), `4` faded (worn or barely visible paint), `5` occluded (a vehicle hides part of a line), `6` curve (the lane visibly bends). If two apply, pick the one that makes the frame hardest.
- Use the magnifier (top left) for accuracy. `u` undoes the last click, `r` resets the frame, `a` and `d` move between frames, and `q` saves and quits.

The order of the clicks is fixed: left line bottom to top, then right line bottom to top. A frame counts only when all 16 decisions are made and it has a tag. Do not change labels after seeing E11 results. If you find a real mistake, fix it and say so in the report.

## 4. What to report

- The number of labeled frames per session and per tag (from `runs/E11/metrics.md`), the selection rule (`selection.json`), and who labeled which session.
- For each session, how its camera was obtained: `manual_clicks` is manual point selection and must be reported as such; `auto_vp` is the automatic vanishing point; `tusimple_copy` means no estimate was found.
- All sessions are test-only, and each session is a group: no own frame is used for training or tuning.
