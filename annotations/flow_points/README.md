# Manual point labels for E10 (optical flow)

This folder holds human-clicked point positions used to check the Lucas-Kanade tracker (rsa/flow.py)
on real TuSimple clips. It is empty on purpose until team members label the clips: the files must be
made by people, never generated or estimated by code.

Clips (rule fixed in configs/E10.yaml `flow.labels` before any result): every 278th clip of the sorted
TuSimple test split, starting at the first, 10 clips. List them with

    .venv/bin/python tools/label_points.py --config configs/E10.yaml --list

Label one clip (about 8 to 10 minutes for 8 points x 5 frames):

    .venv/bin/python tools/label_points.py --config configs/E10.yaml --clip 0 --annotator <name>

For each point: click it on frame 1, then click the same physical point on frames 5, 10, 15, 20
(press x if it is hidden or out of the image). Use corners that are easy to find again: lane-dash
corners, tail lights, licence-plate corners, sign corners, crack ends. Mix road, vehicle and roadside points.

File format (`<date>_<clip>.json`):

    {"clip": "data/tusimple/clips/0530/...", "clip_key": "0530_...", "frames": [1, 5, 10, 15, 20],
     "annotator": "...", "created": "...", "tool": "tools/label_points.py",
     "points": [{"id": 0, "kind": "lane|vehicle|other", "xy": {"1": [x, y], "5": [x, y] or null, ...}}]}

Coordinates are full-resolution 1280x720 image px, origin top-left. After labeling, rerun
`python main.py exp configs/E10.yaml`; the "Manual labels" section of runs/E10/metrics.md then compares
LK (started from the frame-1 click) with the later clicks, next to the constant-position and
ego-homography baselines.
