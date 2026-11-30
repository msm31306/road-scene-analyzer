"""Write the demo videos for the GUI Video tab from TuSimple TEST clips (rule-based choice, no hand picking).

Each TuSimple clip is 20 frames (1 s at 20 fps). A sample joins 10 clips in timestamp order, so it jumps
every second; the tracker simply starts new tracks after a jump.

  samples/video_traffic.mp4      the 10 test clips with the most vehicle boxes in annotations/tusimple_boxes.csv
  samples/video_lane_change.mp4  the first 10 test clips flagged as lane crossings in runs/challenges/lane_levels.csv
  samples/video_highway.mp4      10 easy-level test clips, every 100th of the sorted easy list

Usage:  .venv/bin/python tools/make_sample_videos.py [--root data/tusimple] [--out samples]
The files are TuSimple frames: gitignored (samples/*.mp4), check the TuSimple terms before sharing.
"""
import argparse
import os
import re

import cv2
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 20
N_CLIPS = 10


def clip_dir(image_id):
    return os.path.dirname(image_id)


def stamp(clip):
    m = re.search(r'(\d{10,})', clip)
    return int(m.group(1)) if m else 0


def choose(root):
    boxes = pd.read_csv(os.path.join(ROOT, 'annotations', 'tusimple_boxes.csv'))
    levels = pd.read_csv(os.path.join(ROOT, 'runs', 'challenges', 'lane_levels.csv'))
    veh = boxes[boxes['label'] != 'background']
    traffic = veh['image_id'].value_counts()
    traffic = sorted(traffic.index[:N_CLIPS], key=lambda i: (-traffic[i], i))
    lane_change = sorted(levels.loc[levels['crossing'].astype(bool), 'image_id'])[:N_CLIPS]
    easy = sorted(levels.loc[levels['level'] == 'easy', 'image_id'])[::100][:N_CLIPS]
    out = {}
    for name, ids in (('traffic', traffic), ('lane_change', lane_change), ('highway', easy)):
        out[name] = sorted({clip_dir(i) for i in ids}, key=stamp)
    return out


def write(clips, root, path):
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    vw = cv2.VideoWriter(path, fourcc, FPS, (1280, 720))
    if not vw.isOpened():                       # no H.264 encoder: mp4v still plays after Gradio converts
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (1280, 720))
    n = 0
    for c in clips:
        for k in range(1, 21):
            img = cv2.imread(os.path.join(root, c, f'{k}.jpg'))
            if img is None:
                continue
            if img.shape[:2] != (720, 1280):
                img = cv2.resize(img, (1280, 720))
            vw.write(img)
            n += 1
    vw.release()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(ROOT, 'data', 'tusimple'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'samples'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, clips in choose(a.root).items():
        path = os.path.join(a.out, f'video_{name}.mp4')
        n = write(clips, a.root, path)
        print(f'{path}: {len(clips)} clips, {n} frames')


if __name__ == '__main__':
    main()
