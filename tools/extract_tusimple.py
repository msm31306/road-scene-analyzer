"""Extract the labeled TuSimple frames from the Kaggle archive (manideep1108/tusimple).

Why: the archive is 23 GB because it holds all 20 frames of every clip, but only frame 20 of each
clip is labeled. We copy the 4 label files and only the labeled frames into data/tusimple, using
the same relative paths as the labels' raw_file (clips/<date>/<clip>/20.jpg), so rsa.data reads
them unchanged. Existing files are kept (skip), so this is safe to rerun.

Usage: .venv/bin/python tools/extract_tusimple.py --zip data/_kaggle/tusimple.zip --out data/tusimple
"""
import argparse
import json
import os
import zipfile

LABELS = ['label_data_0313.json', 'label_data_0531.json', 'label_data_0601.json', 'test_label.json']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='data/_kaggle/tusimple.zip')
    ap.add_argument('--out', default='data/tusimple')
    ap.add_argument('--all-frames-for', nargs='*', default=[],
                    help='split files (e.g. splits/tusimple_val.txt splits/tusimple_test.txt) whose clips get '
                         'all 20 frames, for temporal smoothing; other clips keep only the labeled frame 20')
    a = ap.parse_args()
    zf = zipfile.ZipFile(a.zip)
    names = zf.namelist()
    os.makedirs(a.out, exist_ok=True)
    # Label files: match by basename (train labels sit in train_set/, test_label.json at the top).
    for lab in LABELS:
        member = next(n for n in names if n.endswith('/' + lab) or n == lab)
        with zf.open(member) as src, open(os.path.join(a.out, lab), 'wb') as dst:
            dst.write(src.read())
    # Index archive members by their path from 'clips/' on.
    index = {n[n.index('clips/'):]: n for n in names if '/clips/' in n and n.endswith('/20.jpg')}
    counts = {'ok': 0, 'skip': 0, 'missing': 0}
    for lab in LABELS:
        for line in open(os.path.join(a.out, lab)):
            raw = json.loads(line)['raw_file']
            dst = os.path.join(a.out, raw)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                counts['skip'] += 1
                continue
            member = index.get(raw)
            if member is None:
                counts['missing'] += 1
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(member) as src, open(dst, 'wb') as f:
                f.write(src.read())
            counts['ok'] += 1
    # Optional: frames 1..19 of chosen clips (unlabeled; used only as temporal context before frame 20).
    want = set()
    for sp in a.all_frames_for:
        for line in open(sp):
            raw = line.strip()
            if raw:
                want.add(os.path.dirname(raw))
    if want:
        allidx = {n[n.index('clips/'):]: n for n in names if '/clips/' in n and n.endswith('.jpg')}
        for clip in sorted(want):
            for k in range(1, 20):
                rel = f'{clip}/{k}.jpg'
                dst = os.path.join(a.out, rel)
                if os.path.exists(dst) and os.path.getsize(dst) > 0:
                    counts['skip'] += 1
                    continue
                member = allidx.get(rel)
                if member is None:
                    counts['missing'] += 1
                    continue
                with zf.open(member) as src, open(dst, 'wb') as f:
                    f.write(src.read())
                counts['ok'] += 1
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
