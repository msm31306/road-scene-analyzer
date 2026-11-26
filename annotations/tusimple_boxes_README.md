# TuSimple object boxes: PSEUDO-LABELS (not hand-drawn)

`tusimple_boxes.csv` feeds the domain-transfer row of E2/E3 (object CNN trained on BDD100K crops,
evaluated on TuSimple crops) and the overlay examples. The team approved replacing hand-drawn boxes
with detector pseudo-labels, spot-checked and disclosed as such.

**Caveat (must be stated in the report).** These are pseudo-labels from a COCO-pretrained detector
plus a few manual corrections. The domain-transfer metric therefore measures *agreement with a COCO
Faster R-CNN* on TuSimple crops, not true accuracy against human ground truth. Vehicles the detector
missed are absent, so the set is also biased toward easy, clearly visible vehicles.

Regenerate (CPU about 17 min for the detector; `--raw-cache` makes reruns instant):

```
.venv/bin/python tools/pseudo_label_boxes.py --device cpu --raw-cache /some/tmp/raw_dets.json --sheets
```

## Columns

`image_id,x,y,width,height,label,source,score,class_score` (pixels, original 1280x720 frame;
`image_id` relative to `data/tusimple`). `main.tusimple_box_set` uses the first six.

- `source`: `pseudo_fasterrcnn`, `sampled_background`, or `pseudo_fasterrcnn+relabel` (changed by
  `tusimple_boxes_corrections.csv`).
- `score`: merged vehicle score (below); `class_score`: the detector score of the chosen class.
  Both are empty for background boxes.

## Model and thresholds

- torchvision `fasterrcnn_resnet50_fpn_v2(weights='DEFAULT')` = `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`
  (`fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth`, COCO box mAP 46.7), raw detections kept from
  score 0.05, run on CPU, full-resolution RGB.
- Class mapping: COCO car(3) -> `car`, bus(6) -> `bus`, motorcycle(4) -> `motorcycle`,
  truck(8) -> `truck` (outside `object.classes`: counted as unscored by `tusimple_box_set`, so the
  evaluation reports which boxes it skips). Manual relabels can also produce `other_vehicle`
  (unscored).
- **Merged vehicle score >= 0.7.** The detector scores each proposal with a softmax over classes
  and then does per-class regression and NMS, so a pickup or SUV often appears twice on the same
  box (e.g. car 0.69 + truck 0.65) and falls below any per-class threshold. Car/bus/motorcycle/truck
  boxes with IoU >= 0.7 are clustered; the cluster score is the sum of the best score per class
  (capped at 1, approximately P(vehicle)); the label is the top class; the box is the top
  detection's box. This removed cross-class duplicates (one RV as both bus and truck) and
  recovered vehicles that the plain per-class threshold missed.
- Why 0.7: pseudo-labels should favour precision over recall. A missed vehicle only shrinks the
  evaluation set, while a false box is a wrong label. On COCO-style detectors 0.7 is a common
  high-precision operating point, and in the spot check no box at >= 0.7 lay on a non-vehicle
  (signs, guardrails, shadows). Lower thresholds start adding far, ambiguous blobs.
- Short side < 24 px dropped (same rule as BDD crops, `object.min_short_side`); boxes clipped to
  the image.

## Background boxes

1 or 2 per image (seeded), short side drawn from the kept vehicle short sides (x exp(U(-0.2,0.2))),
aspect in [0.67, 1.5], anywhere in the frame (road, roadside, sky). The padded box (pad 0.10, as for
crops) must have IoU < 0.05 **and** intersection / smaller-area < 0.05 with every detection of
**any** COCO class at score >= 0.2. The second test was added after the first spot check: with IoU
alone, small background boxes inside large pickups and large background boxes swallowing distant
cars passed.

## Image selection

60 TuSimple TEST images (`splits/tusimple_test.txt`), seed 353, stratified on the tags in
`cache/tusimple_tags.csv`: every image of the rare tags (faded 3, night 2), then 25 shadow (45 % of
the rest) and 30 easy, each drawn without replacement and sorted by image_id. The test split has 156
easy, 72 shadow, 3 faded, 2 night images, so shadow is over-represented on purpose.

## Counts (after corrections)

| label | boxes | scored? |
|---|---|---|
| car | 189 | yes |
| bus | 1 | yes |
| motorcycle | 0 | yes |
| background | 92 | yes |
| truck | 61 | no (unscored) |
| other_vehicle | 3 | no (unscored) |
| **total** | 346 on 60 images | 282 scored, 64 unscored |

Vehicle short side (px): car median 35 (24 to 232), truck median 54. With 1 bus and 0 motorcycles,
the domain-transfer row effectively measures **car vs background only**. Bus and motorcycle recall
on TuSimple cannot be estimated from this set; the report must say so.

## Known ambiguity: pickups and trucks

COCO puts pickups in `truck`; our 4-class scheme has no truck class, and BDD100K annotators label
pickups inconsistently. Of the 63 `truck` boxes before corrections, a crop-by-crop look found
**38 pickups (60 %)**, 1 SUV (Jeep, relabelled to car), 1 full-size van, 17 real trucks, RVs or buses
(box trucks, semis, flatbeds, a mixer, 2 RVs, 1 school bus relabelled to bus) and 6 too blurry to
tell. These pickups are left as `truck` and skipped by the evaluation. Scoring them as `car` would
be defensible but is a team decision; it would add about 38 car crops.

## Spot check (contact sheets `tusimple_boxes_check_1.jpg` .. `_5.jpg`, 12 images each)

Errors counted by eye: missed large vehicle, wrong class, duplicate box, box on a non-vehicle,
background box containing a vehicle.

| stage | missed | wrong class | duplicate | non-vehicle | bg contains vehicle | total |
|---|---|---|---|---|---|---|
| v1: per-class score >= 0.7, IoU-only background test | 3 | 5 | 3 | 0 | 5 | **16** |
| v2: merged vehicle score, containment-aware background test | 1 | 5 | 1 | 0 | 0 | **7** |
| v3: v2 + `tusimple_boxes_corrections.csv` (6 rows) | 1 | 0 | 0 | 0 | 0 | **1** |

- Wrong class in v1/v2: 2 RVs (one fifth-wheel trailer in two clips, one motorhome) as `bus`, now
  `other_vehicle`; a school bus as `truck`, now `bus`; a Jeep as `truck`, now `car`.
- Remaining miss: a distant dark van or truck at the road centre in
  `clips/0531/1492627586519860071/20.jpg` (about 35 px; no detection at score > 0.1). Smaller far
  vehicles (< about 30 px) are often missed too and are not counted as errors.
- Pickups labelled `truck` are not counted as errors (see above); 6 blurry `truck` boxes could not
  be verified.

## Corrections mechanism

`tusimple_boxes_corrections.csv` (`image_id,x,y,width,height,action,new_label,note`, `#` comments
allowed) is applied by the script after detection. Each row matches the box in the same image with
the highest IoU to the given coordinates (must be >= 0.5, otherwise the script stops). Actions:
`drop`, `relabel` (source gets `+relabel`), `add` (source `manual_correction`). Every applied
correction is printed.
