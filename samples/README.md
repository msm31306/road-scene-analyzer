# Demo samples

Three real TuSimple TEST frames (official test set, 1280x720), copied from data/tusimple:

| sample | TuSimple image_id |
|---|---|
| road_01.jpg | clips/0530/1492626283076624822_0/20.jpg |
| road_02.jpg | clips/0530/1492626265087865031_0/20.jpg |
| road_03.jpg | clips/0530/1492626655850557510_0/20.jpg |

`boxes.csv` holds boxes drawn by eye on a 100 px grid (vehicles plus one background box in road_01
and road_03: a concrete barrier and roadside shrubs). They are demo inputs only, not evaluation labels.
TuSimple data license: check the TuSimple benchmark terms before redistributing these frames.
`tools/make_samples.py` can still write synthetic samples for a machine without the dataset.
