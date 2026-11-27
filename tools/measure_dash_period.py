"""Run experiment E8 (monocular distance, rsa/distance.py): scale factors, camera, dash period on
held-out images, estimator agreement. Usage:
    .venv/bin/python tools/measure_dash_period.py configs/E8.yaml [--limit N]
The lead may wire the same call into `main.py exp` (runners['E8'] = distance.run_e8)."""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import yaml  # noqa: E402

from rsa import distance  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--limit', type=int, default=None, help='first N frames per split (smoke run)')
    ap.add_argument('--runs', default=None, help='override paths.runs (e.g. a scratch folder for smoke runs)')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    if a.runs:
        cfg['paths']['runs'] = a.runs
    m = distance.run_e8(cfg, limit=a.limit)
    print(open(os.path.join(cfg['paths']['runs'], cfg['name'], 'metrics.md')).read())
