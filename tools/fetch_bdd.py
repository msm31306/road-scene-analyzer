"""Download a class-balanced subset of BDD100K and write det_20-style label files.

Source: the Hugging Face mirror dronefreak/BDD100K (byte-identical copies of Berkeley's
bdd100k_images_100k.zip and per-image labels; BDD100K data license allows educational use).
The official portal bdd-data.berkeley.edu is no longer reachable.

Why a subset: the full 100K set is about 5.7 GB, but motorcycles (category 'motor') appear in
only a few thousand images. We keep every image that has a usable bus or motorcycle box, plus a
random sample of the rest, which gives enough car and background crops (car is capped anyway).

Why convert labels: the mirror's metadata uses the 2018 category names ('motor', 'bike',
'person') and COCO [x, y, w, h] boxes. rsa.data.read_bdd expects the det_20 layout
(list of frames, 'labels' with 'category' and 'box2d' x1,y1,x2,y2). We map
motor->motorcycle, bike->bicycle, person->pedestrian so the rest of the code is unchanged.

Usage: .venv/bin/python tools/fetch_bdd.py --out data/bdd100k [--n-other-train 5000] [--workers 16]
       [--zip data/bdd100k/bdd100k_images_100k.zip]
With --zip, images are extracted from the official images zip (one 5.7 GB download from
huggingface.co/datasets/Xing1210/bdd100k, much faster than ~24k single-file requests).
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import urllib.request
import zipfile

REPO = 'https://huggingface.co/datasets/dronefreak/BDD100K/resolve/main/data/images_100k/100k'
SHARDS = {'train': 9, 'val': 2}
RENAME = {'motor': 'motorcycle', 'bike': 'bicycle', 'person': 'pedestrian'}
RARE = {'bus', 'motorcycle'}


def fetch(url, path, tries=4):
    """Download url to path unless it already exists. Returns 'ok', 'skip' or an error string."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return 'skip'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    err = ''
    for _ in range(tries):
        try:
            urllib.request.urlretrieve(url, path + '.part')
            os.replace(path + '.part', path)
            return 'ok'
        except Exception as e:  # network errors: retry, then report
            err = str(e)
    return err


def extract_from_zip(zip_path, jobs):
    """Copy the wanted images out of the official zip. Member paths end with 100k/<split>/<name>."""
    zf = zipfile.ZipFile(zip_path)
    index = {}
    for m in zf.namelist():
        parts = m.split('/')
        if len(parts) >= 3 and parts[-3] == '100k':
            index[(parts[-2], parts[-1])] = m
    res = []
    for url, path in jobs:
        split, name = url.split('/')[-3], url.split('/')[-1]
        if os.path.exists(path) and os.path.getsize(path) > 0:
            res.append('skip')
            continue
        m = index.get((split, name))
        if m is None:
            res.append('missing in zip')
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with zf.open(m) as src, open(path, 'wb') as dst:
            dst.write(src.read())
        res.append('ok')
    return res


def to_det20(row):
    """One mirror metadata row -> one det_20-style frame dict (boxes x1,y1,x2,y2 in px)."""
    o = row['objects']
    labels = []
    for (x, y, w, h), cat, occ, trunc in zip(o['bbox'], o['category'], o['occluded'], o['truncated']):
        labels.append({'category': RENAME.get(cat, cat),
                       'box2d': {'x1': x, 'y1': y, 'x2': x + w, 'y2': y + h},
                       'attributes': {'occluded': bool(occ), 'truncated': bool(trunc)}})
    return {'name': row['file_name'],
            'attributes': {'weather': row['weather'], 'scene': row['scene'], 'timeofday': row['timeofday']},
            'labels': labels}


def usable(frame, cats, min_side):
    return any(l['category'] in cats and min(l['box2d']['x2'] - l['box2d']['x1'],
                                             l['box2d']['y2'] - l['box2d']['y1']) >= min_side
               for l in frame['labels'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/bdd100k')
    ap.add_argument('--n-other-train', type=int, default=5000)
    ap.add_argument('--min-side', type=float, default=24)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--zip', default=None, help='official bdd100k_images_100k.zip to extract from')
    a = ap.parse_args()
    rng = random.Random(a.seed)
    meta_dir = os.path.join(a.out, '_meta')
    jobs, summary = [], {}
    for split, n in SHARDS.items():
        frames = []
        for i in range(n):
            shard = f'shard_{i:03d}'
            mp = os.path.join(meta_dir, f'{split}_{shard}.jsonl')
            fetch(f'{REPO}/{split}/{shard}/metadata.jsonl', mp)
            for line in open(mp):
                f = to_det20(json.loads(line))
                f['_shard'] = shard
                frames.append(f)
        rare = [f for f in frames if usable(f, RARE, a.min_side)]
        other = [f for f in frames if not usable(f, RARE, a.min_side) and usable(f, {'car'}, a.min_side)]
        if split == 'train':
            keep = rare + rng.sample(other, min(a.n_other_train, len(other)))
        else:  # val is later split into val/test by rsa.data: keep every image with a usable vehicle
            keep = rare + other
        keep.sort(key=lambda f: f['name'])
        for f in keep:
            jobs.append((f'{REPO}/{split}/{f.pop("_shard")}/{f["name"]}',
                         os.path.join(a.out, 'images', '100k', split, f['name'])))
        lab_dir = os.path.join(a.out, 'labels', 'det_20')
        os.makedirs(lab_dir, exist_ok=True)
        with open(os.path.join(lab_dir, f'det_{split}.json'), 'w') as fh:
            json.dump(keep, fh)
        summary[split] = {'images_total': len(frames), 'kept': len(keep), 'with_bus_or_motorcycle': len(rare)}
    print(json.dumps(summary, indent=1), flush=True)
    if a.zip:
        res = extract_from_zip(a.zip, jobs)
    else:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda j: fetch(*j), jobs))
    errors = [(j[1], r) for j, r in zip(jobs, res) if r not in ('ok', 'skip')]
    summary['download'] = {'ok': res.count('ok'), 'skip': res.count('skip'), 'errors': len(errors)}
    print(json.dumps(summary['download']))
    with open(os.path.join(a.out, 'fetch_summary.json'), 'w') as fh:
        json.dump({**summary, 'error_examples': errors[:20], 'source': 'huggingface.co/datasets/dronefreak/BDD100K',
                   'category_rename': RENAME}, fh, indent=1)


if __name__ == '__main__':
    main()
